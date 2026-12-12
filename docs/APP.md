# The desktop app and the page

English · [简体中文](i18n/zh/docs/APP.md) · [日本語](i18n/ja/docs/APP.md) · [한국어](i18n/ko/docs/APP.md)

ACE Music V1 Flash has one screen for making songs. The desktop app shows it in its own window; a browser shows the same page at `http://127.0.0.1:23765`. Both talk to the service on this computer that holds the models, and so does the [`acemusic` command](CLI.md): a song made in one appears in the others.

- [Open it](#open-it)
- [The first start of the desktop app](#the-first-start-of-the-desktop-app)
- [The screen](#the-screen)
- [Make a song](#make-a-song)
- [Start from an example](#start-from-an-example)
- [Listen and download](#listen-and-download)
- [Pause, stop and regenerate](#pause-stop-and-regenerate)
- [The score](#the-score)
- [Cover a song](#cover-a-song)
- [The library](#the-library)
- [Settings](#settings)
- [Stop ACE Music](#stop-ace-music)
- [The desktop window and the tray](#the-desktop-window-and-the-tray)
- [When something is wrong](#when-something-is-wrong)

## Open it

| You have | Do this |
| --- | --- |
| The desktop app | Open **ACE Music**. It starts the service and shows the page when the models are ready. |
| The command only | Run `acemusic service start`, then open `http://127.0.0.1:23765` in a browser. `acemusic ps` prints the address if it is another one. |

The page follows your preferred browser language. Use the language menu at the top right to switch languages. Your browser remembers the choice. A link can also set it: `?lang=ja` opens the page in Japanese and saves that choice.

## The first start of the desktop app

The first time, the app goes through four steps before anything is installed:

1. **This computer.** The graphics card, its memory and the system memory.
2. **How the models will run.** The configuration chosen for that card. **Choose my own** opens the choices; **Back to the recommendation** drops yours.
3. **Model files.** The folder that holds the models. **Download the models** fetches what the chosen configuration needs into that folder. It shows the size first, can be stopped, and continues where it stopped.
4. **Start.** The app prepares its Python environment and starts the service, showing the time taken and the log. If a step fails, the message says why and **Retry** runs it again.

The first start downloads Python packages and the models (12.8 GiB on a Mac), so it takes a while. Later starts go straight to the page. **Setup…** in the application menu opens the steps again.

## The screen

<p align="center"><img src="images/app-page.png" width="900" alt="The page: Compose on the left, Library in the middle, Current song on the right, the player along the bottom"></p>

<p align="center"><b>The page after choosing an example.</b> <b>Compose</b> (left) takes the description and the lyrics, <b>Library</b> (middle) lists every song, <b>Current song</b> (right) shows the plan, the score and the timings of the song you selected, and the player runs along the bottom.</p>

The top bar shows the state of the models and of the current song:

| Top bar | Meaning |
| --- | --- |
| Green dot, **Ready** | The models are loaded. While they load it says **Warming up** and **Generate** is off. |
| **4-bit**, **8-bit**, **BF16** | The language model's precision. On a Mac, click it to choose another and press **Reload model**. |
| **Settings** | How the models run, the folders, and stopping the service |
| **Performance profile** | Measure how fast this computer makes songs ([PROFILE.md](PROFILE.md)) |
| **Idle**, **Queued**, **Generating**, **Paused**, **Done** | The state of the current song |

## Make a song

1. In **Description**, say what the song should sound like: style, instruments, mood, voice, tempo.
2. In **Lyrics**, write the words. Put section tags such as `[Verse]` and `[Chorus]` on their own lines. Leave it empty for an instrumental.
3. Press **Generate**.

The song appears in the library and becomes the current song. The model first writes a plan (tempo, key, metre, length, language), shown at the top of **Current song**, and then the music. With **Streaming** on, the player can start as soon as the first audio is ready, while the rest is still being written.

| Under the lyrics | Meaning |
| --- | --- |
| **Audio** / **Score + audio** / **Score** | What to make. **Score + audio** writes a musical score first and then music that follows it; **Score** writes only the score. |
| **Streaming** | On: hear the song while it is made. Off: the audio is rendered once at the end. |
| **−** 1 **+** | How many songs to make from this description, each with another seed |

**Advanced settings** holds the rest. Empty fields are decided by the model.

| Advanced setting | Meaning |
| --- | --- |
| **Seed** | −1 draws a random one. The same seed with the same settings gives the same song. |
| **Concurrency** | How many songs may be generated at once, 1 to 4 |
| **Target length**, **Maximum length** | Seconds, up to 600 |
| **BPM**, **Key**, **Time signature** | Fix the tempo, the key (`A minor`) or the metre (`4/4`) |
| **DiT solver**, **DiT steps**, **DiT guidance**, **Recompute tail** | How the audio model renders. The defaults are the tested ones. |
| **Language model sampling** | Temperature, top-k, top-p and repetition penalty for the plan, the score and the music. **Reset** restores the defaults. |

## Start from an example

<p align="center"><img src="images/app-prompts.png" width="900" alt="The prompt library: a list of example prompts with style and language tags and a Use button each"></p>

<p align="center"><b>The prompt library.</b> 200 examples in 30 languages, filtered by text, language and style. <b>Use</b> fills the description and the lyrics; a click on the text shows the lyrics first.</p>

Three buttons at the top of **Compose**:

| Button | What it does |
| --- | --- |
| Dice | Fills in a random example |
| Book | Opens the prompt library: **Examples** that come with ACE Music, and **Mine**, the ones you saved |
| Bookmark | Saves the description and lyrics you have typed as a prompt of your own |

Saved prompts can be renamed, edited and deleted under **Mine**. The command shares them: `acemusic examples --mine`.

## Listen and download

The player at the bottom plays the current song: play and pause, previous and next song, back 10 seconds, from the start, and like or dislike. While a song is being generated, the page shows how many seconds are ready to play.

In **Current song**:

| Control | What it does |
| --- | --- |
| The title | Edit it to rename the song |
| **Download** | Saves the song as FLAC (lossless), MP3 (320 kbps) or WAV (24-bit); choose the format beside it |
| **Copy** | Copies the description or the lyrics |
| **Reuse inputs** | Puts this song's description, lyrics and settings back into **Compose** |
| Bookmark | Saves this song's description and lyrics as a prompt |
| **Change artwork** | Replaces the cover image with a PNG, JPEG or WebP of yours |
| **Stage timings** | How long the language model, the DiT and the decoder took, and the log |

## Pause, stop and regenerate

Beside **Generate**, the pause button pauses the song being made and turns into **Resume**; the stop button ends it. A stopped song keeps the audio it has and can be played and downloaded.

**Regenerate from a point** keeps the beginning of a finished or stopped song and writes the rest again:

1. Open **Regenerate from a point** in **Current song**.
2. Set **Cut point (s)**, the second up to which the song is kept. **New seed** is optional.
3. Press **Regenerate from the cut**.

The result is a new song in the library; the original stays.

## The score

A song made with **Score + audio** or **Score** has a musical score, shown in **Score** in three views:

| View | Shows |
| --- | --- |
| **Roll** | A piano roll. Drag a note to move it, press Delete to remove it, double-click to add one. |
| **Staff** | Sheet music |
| **ABC** | The score as text, in [ABC notation](https://abcnotation.com/). Edit it and press **Apply changes**. |

The play button under the score plays the notes alone, without the song.

| Button | What it does |
| --- | --- |
| **Generate audio** | Makes a new song that follows the score as it is now, with your edits |
| **Redo from this bar** | Keeps the score up to the bar at the play position and writes the rest again |
| **Import** | Loads a score from an `.abc` file |

## Cover a song

A cover keeps a song's melody and chords and gives it a new arrangement.

1. Select the song in the library and press **Make a cover**, or drag it from the library onto **Reference song** in **Compose**.
2. Write a description of the new arrangement. When the lyrics box is empty, the original's lyrics are filled in; change them if you want.
3. Press **Generate**.

To cover a recording of your own, add it first with **Upload audio**.

A song that was generated with a score is covered directly. Any other song has to be turned into a score first, which needs SheetSage2, a separate download. The first time, the page shows the steps to install it; [COVER.md](COVER.md) has them too.

## The library

| Control | What it does |
| --- | --- |
| Search | Finds songs by title, description, lyrics or seed |
| **Upload audio** | Adds an audio file of yours, up to 300 MB |
| Workspace menu | Shows one workspace. Workspaces keep projects apart. |
| **⋯** | Creates, renames and deletes workspaces and playlists |
| **All songs** | Shows one playlist |
| **Newest** / **Oldest** / **Most liked** | The order |
| **List** / **Covers** | Rows, or a grid of cover images |

A click on a song makes it the current song. In **Current song**, **Workspace** moves the song to another workspace and **Playlists** adds it to playlists or removes it.

In **Current song**, choose **Delete song** and confirm to permanently remove the song, its library files and all playlist entries. Copies you downloaded stay on disk.

The songs are files in the audio folder shown in **Settings**. They stay there when ACE Music is updated or removed.

## Settings

<p align="center"><img src="images/app-settings.png" width="900" alt="The Settings dialog: How the models run, Folders, Service with a Stop the service button, and Save and restart the service"></p>

<p align="center"><b>Settings.</b> How the models run and the two folders are saved together with <b>Save and restart the service</b>. <b>Stop the service</b> shuts ACE Music's models down.</p>

| Section | What it sets |
| --- | --- |
| **How the models run** | **Use the recommended configuration** follows what was chosen for this computer's graphics card. **Choose my own** lets you pick streamed or staged generation and, with an NVIDIA card, the language model's precision and the memory-saving switches. Staged generation writes the whole song before rendering any audio: it needs less memory, and you hear nothing until the end. |
| **Folders** | Where the model files are, and where songs are kept |
| **Desktop** (desktop app only) | **Minimize to the tray when closed** |
| **Service** (browser only) | **Stop the service** |

Saving restarts the service, which loads the models again. It is refused while a song is being generated.

## Stop ACE Music

While ACE Music runs, the models stay in memory so that the next song starts at once. Stopping it gives that memory back.

| You use | To stop |
| --- | --- |
| The desktop app | Close the window. The app stops the service it started. With **Minimize to the tray when closed** on, use **Stop service and quit** in the tray icon's menu. |
| The page in a browser | **Settings**, then **Stop the service**, and confirm. The page then says **The service has stopped** and can be closed. |
| A terminal | `acemusic service stop`, or Ctrl-C in the terminal that runs `acemusic serve` |

A song that is being generated when the service stops ends where it is; what it has is kept.

If none of these works, end the `acemusic` process with the system's own tool (Activity Monitor on a Mac, Task Manager on Windows, `kill` on Linux). The model processes it started end with it.

To use ACE Music again, open the desktop app, or run `acemusic service start` and reload the page.

## The desktop window and the tray

| Action | Result |
| --- | --- |
| Close the window | Stops the service if this app started it. A service that was already running, started from a terminal for example, is left running. |
| Close the window with **Minimize to the tray when closed** on | The window hides; the app and the service keep running |
| Click the tray icon | Shows the window |
| Tray menu, **Quit (keep service running)** | Closes the app; the page in a browser and the command keep working |
| Tray menu, **Stop service and quit** | Shuts down the service, then closes the app |
| Application menu, **Reconnect to service** | Goes back to the start screen and connects or starts again |
| Application menu, **Show last saved file** | Shows the last downloaded song or score in the file manager |

Downloads open the system's Save dialog. Links to other websites open in your browser.

Where the app keeps its Python environment, how upgrades work and how to build the app are in [desktop.md](desktop.md).

## When something is wrong

| What you see | What to do |
| --- | --- |
| **Warming up** for a long time | The models are loading; the first load after a download is the slowest. If it does not finish, read `~/.config/acemusic/service.log`. |
| **Warm-up failed** | Read the service log. Check in **Settings** that the model folder is the right one, then stop and start ACE Music. |
| **Generate** is greyed out | The models are not ready yet; wait for **Ready** in the top bar |
| "The local service was updated; this page is still the older version" | Press **Reload page** |
| The browser cannot open the page | The service is not running. Open the desktop app or run `acemusic service start`. `acemusic ps` prints the address. |
| The computer runs out of memory | In **Settings**, choose staged generation or a smaller language model, or close other programs that use the graphics card |
| **Install SheetSage2 first** | Covers of songs without a score need it; follow the steps on the page or in [COVER.md](COVER.md) |
