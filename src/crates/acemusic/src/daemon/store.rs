//! File-backed service state beside the existing song, event and computation files.
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub status: String,
    /// Status at Session.save's equivalent checkpoint, independent of live progress.
    #[serde(default)]
    pub saved_status: String,
    /// The queue and loaded sessions exist only for the current process.
    #[serde(skip)]
    pub enqueued: bool,
    #[serde(skip)]
    pub loaded: bool,
    pub options: Value,
    pub input: Value,
    #[serde(default)]
    pub parameter_contract: Value,
    // song.json remains the sole persisted source of library fields.
    #[serde(skip)]
    pub song: Value,
    pub attempt: String,
    pub checkpoint: Option<String>,
    /// Published audio available to playback, including progress since the last checkpoint.
    pub samples: u64,
    /// History uses the last saved cursor.
    #[serde(default)]
    pub saved_samples: u64,
    pub group_key: String,
    pub capacity: usize,
    pub updated: f64,
    #[serde(default)]
    pub elapsed: f64,
    pub intent: Option<String>,
    pub engine_seq: u64,
    /// Reserve a resume/retake ahead of ordinary queued songs.
    #[serde(default)]
    pub reserved: bool,
}

pub fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

impl Job {
    pub fn public_status(&self) -> &str {
        match self.status.as_str() {
            "dispatching" | "preparing" => "queued",
            "pausing" => "running",
            status => status,
        }
    }

    pub fn public(&self) -> Value {
        self.public_with_cover(matches!(self.status.as_str(), "complete" | "stopped"))
    }

    /// Library.song uses either the supplied finished flag or the existing final cover file.
    pub fn public_with_cover(&self, finished: bool) -> Value {
        let mut song = json!({
            "title": self.song["title"],
            "rating": self.song.get("rating").unwrap_or(&json!(0)),
            "workspace": self.song.get("workspace").unwrap_or(&json!("default")),
        });
        if !super::library::truthy(&song["title"]) {
            song["title"] = super::library::song(&self.options, &json!({}))["title"].clone();
        }
        let version = if super::library::truthy(&self.song["cover_upload"]) {
            let version = super::library::text(&self.song["cover_version"]);
            format!("upload{version}")
        } else if finished {
            "final".into()
        } else {
            "draft".into()
        };
        song["cover"] = json!(format!("/api/sessions/{}/cover?v={version}", self.id));
        if let Some(map) = song.as_object_mut() {
            map.remove("cover_upload");
            map.remove("cover_version");
        }
        json!({"id": self.id, "status": self.public_status(), "options": self.options, "song": song})
    }
}

/// Creation order keeps the queue stable across restart; it is not a new queue policy.
#[derive(Serialize)]
struct SavedJob {
    order: u64,
    #[serde(flatten)]
    job: Job,
}

pub struct Store {
    root: PathBuf,
    jobs: HashMap<String, SavedJob>,
    order: Vec<String>,
    next_order: u64,
    sequences: HashMap<String, u64>,
}

/// JSON files are written to a temporary file and then renamed into place.
/// Sync before replacement so an acknowledged state never names a partially written JSON file.
pub(super) fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    write_atomic(path, |file| {
        serde_json::to_writer(&mut *file, value)?;
        file.write_all(b"\n")?;
        Ok(())
    })
}

pub(super) fn write_atomic(path: &Path, write: impl FnOnce(&mut File) -> Result<()>) -> Result<()> {
    let temporary = path.with_extension(format!("{}.tmp", super::new_id()));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        write(&mut file)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        #[cfg(unix)]
        File::open(path.parent().context("Missing state directory")?)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

impl Store {
    pub fn open(root: &Path) -> Result<Self> {
        fs::create_dir_all(root)?;
        let mut records = Vec::new();
        for entry in fs::read_dir(root)? {
            let directory = entry?.path();
            let path = directory.join("session.json");
            if !path.is_file() {
                continue;
            }
            // Deserialize the job directly: serde's flattened buffering cannot retain
            // arbitrary-precision JSON numbers while also decoding f64 timestamps.
            let value: Value = serde_json::from_slice(&fs::read(&path)?)?;
            let mut saved = SavedJob {
                order: value["order"].as_u64().context("Missing creation order")?,
                job: serde_json::from_value(value)
                    .with_context(|| format!("Cannot read {}", path.display()))?,
            };
            if directory.file_name().and_then(|name| name.to_str()) != Some(&saved.job.id)
                || !super::valid_id(&saved.job.id)
            {
                bail!("Session ID does not match {}", path.display());
            }
            let song = directory.join("song.json");
            saved.job.song = if song.is_file() {
                serde_json::from_slice(&fs::read(song)?)?
            } else {
                json!({})
            };
            // Restart restores the last computation save. It never reconstructs a queue.
            if !saved.job.saved_status.is_empty() {
                saved.job.status = saved.job.saved_status.clone();
            }
            saved.job.samples = saved.job.saved_samples;
            saved.job.reserved = false;
            saved.job.intent = None;
            records.push(saved);
        }
        records.sort_by_key(|saved| saved.order);
        let next_order = records.last().map_or(0, |saved| saved.order + 1);
        let order = records.iter().map(|saved| saved.job.id.clone()).collect();
        let jobs = records
            .into_iter()
            .map(|saved| (saved.job.id.clone(), saved))
            .collect();
        Ok(Self {
            root: root.into(),
            jobs,
            order,
            next_order,
            sequences: HashMap::new(),
        })
    }

    pub fn get(&self, id: &str) -> Result<Job> {
        self.jobs
            .get(id)
            .map(|saved| saved.job.clone())
            .with_context(|| format!("No song {id}"))
    }

    pub fn remove(&mut self, id: &str) -> Result<()> {
        for name in ["session.json", "song.json", "events.jsonl"] {
            let path = self.root.join(id).join(name);
            if path.exists() {
                fs::remove_file(path)?;
            }
        }
        self.forget(id);
        Ok(())
    }

    fn forget(&mut self, id: &str) {
        self.jobs.remove(id);
        self.sequences.remove(id);
        self.order.retain(|key| key != id);
    }

    pub(super) fn delete_song(&mut self, id: &str, library: &Value) -> Result<()> {
        // Move the whole song out of the startup scan before unlinking any files.
        // A failed library write must leave the session playable.
        let output = self.root.parent().context("Missing output directory")?;
        let song = self.root.join(id);
        let source = output.join("cover-sources").join(id);
        let staging = output.join(format!(".deleting-{}", super::new_id()));
        let staged_song = staging.join("song");
        let staged_source = staging.join("source");
        let has_source = source.try_exists()?;
        fs::create_dir(&staging)?;
        let result = (|| {
            fs::rename(&song, &staged_song)?;
            if has_source {
                fs::rename(&source, &staged_source)?;
            }
            self.put_document("library", library)
        })();
        if let Err(error) = result {
            if staged_source.try_exists()? {
                fs::rename(staged_source, source)?;
            }
            if staged_song.try_exists()? {
                fs::rename(staged_song, song)?;
            }
            fs::remove_dir(staging)?;
            return Err(error);
        }
        self.forget(id);
        // The library change is committed. A cleanup error cannot restore a partially
        // unlinked song, so report the remaining directory to the service log.
        if let Err(error) = fs::remove_dir_all(&staging) {
            eprintln!("Cleaning up deleted song in {}: {error}", staging.display());
        }
        Ok(())
    }

    pub fn jobs(&self) -> Result<Vec<Job>> {
        self.order.iter().map(|id| self.get(id)).collect()
    }

    /// Append the event to events.jsonl, then save the service snapshot.
    /// As in Session.emit/save, these are separate file writes, not a database transaction.
    pub fn save(&mut self, job: &Job, events: Vec<Value>) -> Result<()> {
        let directory = self.root.join(&job.id);
        fs::create_dir_all(&directory)?;
        let path = directory.join("events.jsonl");
        let mut sequence = match self.sequences.get(&job.id) {
            Some(sequence) => *sequence,
            None => Self::last_sequence(&path)?,
        };
        let mut file = if events.is_empty() {
            None
        } else {
            Some(OpenOptions::new().append(true).create(true).open(&path)?)
        };
        for mut event in events {
            sequence += 1;
            event["id"] = json!(job.id);
            event["seq"] = json!(sequence);
            if event.get("elapsed").is_none() {
                event["elapsed"] = json!(job.elapsed);
            }
            let stream = file.as_mut().context("Missing event stream")?;
            serde_json::to_writer(&mut *stream, &event)?;
            stream.write_all(b"\n")?;
        }
        if let Some(file) = file {
            file.sync_all()?;
        }
        self.sequences.insert(job.id.clone(), sequence);
        if self
            .jobs
            .get(&job.id)
            .is_none_or(|saved| saved.job.song != job.song)
        {
            write_json(&directory.join("song.json"), &job.song)?;
        }
        self.register(job)
    }

    /// Import only service metadata; leave the song's song.json and events.jsonl bytes as they are.
    pub fn register(&mut self, job: &Job) -> Result<()> {
        let directory = self.root.join(&job.id);
        let order = self
            .jobs
            .get(&job.id)
            .map_or(self.next_order, |saved| saved.order);
        let saved = SavedJob {
            order,
            job: job.clone(),
        };
        write_json(&directory.join("session.json"), &saved)?;
        if !self.jobs.contains_key(&job.id) {
            self.next_order += 1;
            self.order.push(job.id.clone());
        }
        self.jobs.insert(job.id.clone(), saved);
        Ok(())
    }

    /// Loading a saved session changes its live view without writing a new checkpoint.
    pub fn mark_loaded(&mut self, id: &str) -> Result<Job> {
        let saved = self.jobs.get_mut(id).context("Missing session")?;
        saved.job.loaded = true;
        if saved.job.status == "running" {
            saved.job.status = "paused".into();
        }
        Ok(saved.job.clone())
    }

    fn last_sequence(path: &Path) -> Result<u64> {
        if !path.is_file() {
            return Ok(0);
        }
        let mut sequence = 0;
        for line in BufReader::new(File::open(path)?).lines() {
            let event: Value = serde_json::from_str(&line?)?;
            sequence = event["seq"].as_u64().context("Missing event sequence")?;
        }
        Ok(sequence)
    }

    pub fn transition(&mut self, job: &mut Job, status: &str) -> Result<()> {
        job.status = status.into();
        if matches!(status, "stopped" | "failed") {
            job.updated = now();
            job.saved_status = status.into();
        }
        let events = if matches!(status, "queued" | "dispatching" | "preparing") {
            Vec::new()
        } else if status == "pausing" {
            vec![json!({"event":"status", "status":"pausing"})]
        } else {
            vec![json!({"event":"status", "status":job.public_status(), "samples":job.samples})]
        };
        self.save(job, events)
    }

    pub fn events(&self, id: &str, since: u64) -> Result<Vec<Value>> {
        self.get(id)?;
        let file = File::open(self.root.join(id).join("events.jsonl"))?;
        let mut events = Vec::new();
        for line in BufReader::new(file).lines() {
            let mut event: Value = serde_json::from_str(&line?)?;
            if event["seq"].as_u64().context("Missing event sequence")? <= since {
                continue;
            }
            if event["event"] == "plan" {
                event
                    .as_object_mut()
                    .context("Invalid event")?
                    .remove("text");
            }
            events.push(event);
            if events.len() == 256 {
                break;
            }
        }
        Ok(events)
    }

    pub fn document(&self, name: &str, default: Value) -> Result<Value> {
        let path = self.root.join(format!("{name}.json"));
        match fs::read(path) {
            Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(default),
            Err(error) => Err(error.into()),
        }
    }

    pub fn put_document(&self, name: &str, value: &Value) -> Result<()> {
        write_json(&self.root.join(format!("{name}.json")), value)
    }

    /// Reject stale attempts and duplicate facts before they can modify state or events.
    pub fn fact(&mut self, fact: &Value) -> Result<bool> {
        let Some(id) = fact["job"].as_str() else {
            return Ok(false);
        };
        let Ok(mut job) = self.get(id) else {
            return Ok(false);
        };
        let sequence = fact["sequence"].as_u64().unwrap_or(0);
        if fact["attempt"] != job.attempt
            || sequence <= job.engine_seq
            || !matches!(
                job.status.as_str(),
                "dispatching" | "running" | "pausing" | "preparing"
            )
        {
            return Ok(false);
        }
        if sequence != job.engine_seq + 1 {
            bail!(
                "Engine event gap for {id}: expected {}, received {sequence}",
                job.engine_seq + 1
            );
        }
        job.engine_seq = sequence;
        if let Some(elapsed) = fact["elapsed"]
            .as_f64()
            .filter(|value| value.is_finite() && *value >= 0.0)
        {
            job.elapsed = job.elapsed.max(elapsed);
        }
        let mut events = Vec::new();
        match fact["kind"].as_str().unwrap_or("") {
            "started" => {
                job.status = "running".into();
                events.push(
                    json!({"event":"status", "status":job.public_status(), "seed":fact["seed"]}),
                );
            }
            "progress" => {
                let event = fact["data"].clone();
                if event["event"] == "audio" {
                    let start = event["start"].as_u64().unwrap_or(u64::MAX);
                    let end = event["end"].as_u64().unwrap_or(0);
                    if start != job.samples || end < start {
                        bail!("Invalid committed audio range");
                    }
                    job.samples = end;
                }
                events.push(event);
            }
            "checkpoint" => {
                let file = fact["file"].as_str().unwrap_or("");
                if file != format!("compute-{}.npz", job.attempt) {
                    bail!("Invalid checkpoint reference");
                }
                if fact["samples"].as_u64() != Some(job.samples) {
                    bail!("Checkpoint does not match committed audio");
                }
                job.checkpoint = Some(file.into());
                job.saved_samples = job.samples;
                job.saved_status = fact["status"].as_str().unwrap_or(&job.status).into();
                job.updated = now();
            }
            "finished" => {
                // A pause is acknowledged only after a checkpoint for this attempt exists.
                let saved =
                    job.checkpoint.as_deref() == Some(&format!("compute-{}.npz", job.attempt));
                job.status = match (fact["outcome"].as_str(), saved) {
                    (Some("complete"), true) => "complete",
                    (Some("paused"), true) => "paused",
                    _ => "failed",
                }
                .into();
                if job.status != "paused" {
                    job.intent = None;
                }
                if saved {
                    job.saved_status = job.status.clone();
                }
                events.push(json!({"event":"status", "status":job.status, "samples":job.samples}));
            }
            _ => bail!("Unknown execution fact"),
        }
        self.save(&job, events)?;
        Ok(true)
    }

    /// stop_after applies only after every member of the group has returned.
    /// A stopped member therefore remains paused while another member is still computing.
    pub fn finish_group(&mut self, ids: &[String]) -> Result<()> {
        for id in ids {
            let mut job = self.get(id)?;
            if job.status == "paused" && job.intent.as_deref() == Some("stop") {
                job.intent = None;
                self.transition(&mut job, "stopped")?;
            }
        }
        Ok(())
    }

    /// Never replay an uncertain GPU assignment automatically after a crash.
    pub fn recover(&mut self) -> Result<()> {
        for mut job in self.jobs()? {
            if matches!(
                job.status.as_str(),
                "running" | "pausing" | "dispatching" | "preparing"
            ) {
                self.transition(&mut job, "failed")?;
                self.save(
                    &job,
                    vec![json!({
                        "event": "error",
                        "message": "Service or engine interrupted; execution was not replayed",
                    })],
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDirectory(PathBuf);

    impl TestDirectory {
        fn new() -> Self {
            Self(std::env::temp_dir().join(format!("acemusic-store-{}", super::super::new_id())))
        }
    }

    impl Drop for TestDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn job() -> Job {
        Job {
            id: "a".repeat(32),
            status: "dispatching".into(),
            saved_status: "queued".into(),
            enqueued: true,
            loaded: true,
            options: json!({}),
            input: json!({}),
            parameter_contract: json!({}),
            song: json!({}),
            attempt: "b".repeat(32),
            checkpoint: None,
            samples: 0,
            saved_samples: 0,
            group_key: "group".into(),
            capacity: 1,
            updated: now(),
            elapsed: 0.0,
            intent: None,
            engine_seq: 0,
            reserved: false,
        }
    }

    #[test]
    fn failed_library_write_restores_song_and_transcription_source() -> Result<()> {
        let directory = TestDirectory::new();
        let root = directory.0.join("versions");
        let mut store = Store::open(&root)?;
        let job = job();
        store.save(&job, vec![])?;
        let source = directory.0.join("cover-sources").join(&job.id);
        fs::create_dir_all(&source)?;
        fs::write(source.join("song.flac"), b"audio")?;
        // A directory in place of the document makes the final rename fail.
        fs::create_dir(root.join("library.json"))?;
        assert!(store.delete_song(&job.id, &json!({})).is_err());
        assert_eq!(fs::read(source.join("song.flac"))?, b"audio");
        assert!(store.get(&job.id).is_ok());
        assert!(Store::open(&root)?.get(&job.id).is_ok());
        Ok(())
    }

    #[test]
    fn pause_requires_durable_checkpoint_and_fences_old_attempts() -> Result<()> {
        let directory = TestDirectory::new();
        let mut store = Store::open(&directory.0)?;
        let mut job = job();
        job.status = "pausing".into();
        job.intent = Some("stop".into());
        store.save(&job, vec![])?;
        let fact = json!({"job":job.id,"attempt":job.attempt,"sequence":1,"kind":"checkpoint",
                          "file":format!("compute-{}.npz",job.attempt),"samples":0});
        assert!(store.fact(&fact)?);
        assert!(!store.fact(&fact)?);
        let mut stale = fact.clone();
        stale["attempt"] = json!("old");
        stale["sequence"] = json!(2);
        assert!(!store.fact(&stale)?);
        assert!(
            store.fact(&json!({"job":job.id,"attempt":job.attempt,"sequence":2,
                                  "kind":"finished","outcome":"paused"}))?
        );
        assert_eq!(store.get(&job.id)?.status, "paused");
        store.finish_group(&[job.id.clone()])?;
        assert_eq!(store.get(&job.id)?.status, "stopped");
        assert_eq!(store.events(&job.id, 0)?.len(), 2);
        Ok(())
    }
    #[test]
    fn unacknowledged_pause_fails_and_restart_does_not_replay() -> Result<()> {
        let directory = TestDirectory::new();
        let mut store = Store::open(&directory.0)?;
        let job = job();
        store.save(&job, vec![])?;
        store.fact(&json!({"job":job.id,"attempt":job.attempt,"sequence":1,
                          "kind":"finished","outcome":"paused"}))?;
        assert_eq!(store.get(&job.id)?.status, "failed");
        store.save(&job, vec![])?;
        store.recover()?;
        assert_eq!(store.get(&job.id)?.status, "failed");
        Ok(())
    }

    #[test]
    fn files_preserve_events_collections_and_order_after_restart() -> Result<()> {
        let directory = TestDirectory::new();
        let mut store = Store::open(&directory.0)?;
        let mut first = job();
        first.song = json!({"title": "Original title", "rating": 1});
        store.save(
            &first,
            vec![json!({"event": "plan", "text": "private plan"})],
        )?;
        let mut second = first.clone();
        second.id = "c".repeat(32);
        store.save(&second, vec![])?;
        let prompts = json!({"prompts": [{"caption": "Saved prompt", "lyrics": "Words"}]});
        store.put_document("prompts", &prompts)?;
        drop(store);

        let mut reopened = Store::open(&directory.0)?;
        assert_eq!(
            reopened
                .jobs()?
                .iter()
                .map(|job| &job.id)
                .collect::<Vec<_>>(),
            vec![&first.id, &second.id]
        );
        assert_eq!(reopened.get(&first.id)?.song, first.song);
        assert_eq!(reopened.document("prompts", json!({}))?, prompts);
        reopened.save(&first, vec![json!({"event": "metadata"})])?;
        let events = reopened.events(&first.id, 0)?;
        assert_eq!(events[0]["seq"], 1);
        assert!(events[0].get("text").is_none());
        assert_eq!(events[1]["seq"], 2);

        let folder = directory.0.join(&first.id);
        let raw = fs::read_to_string(folder.join("events.jsonl"))?;
        assert!(raw.contains("private plan"));
        let metadata: Value = serde_json::from_slice(&fs::read(folder.join("session.json"))?)?;
        assert!(metadata.get("song").is_none());
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(folder.join("song.json"))?)?,
            first.song
        );
        Ok(())
    }
}
