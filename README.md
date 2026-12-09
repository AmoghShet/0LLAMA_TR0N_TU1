# ARES

A terminal harness for local Ollama models, styled after the Grid. ARES answers in character, and can act: read and change files, run commands, search the web, listen and speak — showing each action plainly and asking before anything that changes your machine.

Unofficial fan project inspired by the TRON films; not affiliated with or endorsed by Disney.

Tested on macOS 27 with Ollama 0.40.21, Python 3.10 and Textual 6.6.

## Start

```bash
pip install -r requirements.txt
bin/ares
```

Run `bin/ares` from the project folder you want ARES to work in: that folder is its workspace. An alias makes it available everywhere (a symlink will not work):

```bash
alias ares="/path/to/this/repo/bin/ares"
```

Options: `--workspace PATH`, `--base-url URL` (default `http://localhost:11434`), `--model NAME`.

## What ARES can do

Ask in plain language. When a task needs it, ARES uses one of its tools, one step at a time, and the transcript shows exactly what it did:

| Tool | What it does | Asks first? |
|---|---|---|
| `read_file` | Reads a file (with line numbers) or lists a folder | Only outside the workspace, or for a file that looks like credentials |
| `write_file` | Creates or replaces a file inside the workspace; replaces only a file it read (or wrote) in this session | Always, showing the diff |
| `edit_file` | Replaces one exact piece of text in a file | Always, showing the diff |
| `run_shell` | Runs one command in the workspace (30 s limit) | Unless it is a plain read-only command such as `ls`, `cat`, `grep`, `git status`, `date` |
| `web_search` | Searches the web (Tavily, DuckDuckGo behind it; see below) | Once per request, unless you asked for the web |
| `web_fetch` | Reads a web page as text | Unless you typed the address or a search returned it |

The approval screen shows the exact command or path. Type `/yes` to allow it once, `/no [reason]` to refuse and let ARES try something else, or press Esc to refuse and stop. For reads, `/always` remembers that exact request until you quit.

Things to know before trusting it:

- ARES never writes outside the workspace, into any `.git` folder, or into its own files. In your home folder (or `/`) the sector is **READ-ONLY**: files cannot be created or changed, only the read-only commands (`ls`, `cat`, `grep`, `git status`, `date`, `whoami`, `uname`, `uptime`, `echo` …) run, the header shows `READ-ONLY`, and ARES is told so in one line. ARES's own records (memories, traces, saved sessions under `~/.ares`) and shell profiles such as `~/.zshrc` are never read without asking — the records not at all. `/sector <folder>` binds a project folder without restarting (it starts a new session; memories are kept); `/sector` alone shows the current one.
- Commands that `run_shell` runs get your environment minus every variable whose name contains `KEY`, `TOKEN`, `SECRET`, `PASSWORD` or `CREDENTIAL` (any case), so API keys in your shell profile are not handed to model-written commands.
- The read-only command list is a convenience, **not a security boundary**: it decides what you are asked about. Known gap: a `clean` filter configured in a repository can still run when ARES runs `git diff` without asking.
- A small local model is good at short tasks (one to five steps) with you watching. It is not reliable for long unattended work. A turn stops after 8 tool steps. Measured on tasks that need four to ten steps (16 attempts each; the test report is kept locally and is not in this repository): `ibm/granite4:3b-h` succeeded 0% of the time and `qwen3.5:4b` 31%. Having the module write a step-by-step plan first did not help (13% and 19%). That is a limit of the modules, not something a plan fixes.
- Output longer than a screenful is saved under `~/.ares/spill/` and ARES is told where.

## Web (UPLINK)

- `/web <query>` searches and answers from the results. With a module that has tools, ARES can also call `web_search` and `web_fetch` by itself.
- Search goes to **Tavily** when `TAVILY_API_KEY` is set in the environment (free plan: 1,000 searches a month at tavily.com). If Tavily fails for any reason — no key, rejected key, used-up allowance, rate limit, timeout — ARES searches **DuckDuckGo** through the `ddgs` library instead (no key; `ddgs` may draw on other engines behind DuckDuckGo). The backup is never silent: the transcript names the provider that answered, and a backup answer is shown in amber with the reason (for example `Tavily: key rejected (HTTP 401)`). The boot line says which providers are available. The trace records the provider for each search.
- Search and fetch are the only features that send anything off your machine. A search ARES starts itself asks first, once per request (`/yes` covers every search in that request, `/no` refuses them all), unless your message says web, online, internet or google, or you used `/web`; only the query is sent, to Tavily or DuckDuckGo, and it is always shown. ARES never shows, logs or stores the key, and commands run by `run_shell` do not see it. A page is fetched without asking only if you typed its address or a search returned it; any other address asks first. Addresses on your own machine or local network are refused.
- Web text is passed to the module marked as untrusted data. Pages that need JavaScript return no text.

## Voice

**Speaking to ARES (RECEIVING).** Build the helper once:

```bash
swiftc -O ares/rx/ares_rx.swift -o ares/rx/ares_rx
```

Press `ctrl+r` to start listening and `ctrl+r` again to finish; the prompt box turns hot and shows `● RECEIVING` with a live level meter, the text appears in it as you speak, and nothing is sent until you press Enter (the box then says `HEARD — Enter to send`). Esc cancels. macOS will ask once to let your terminal app use the microphone. Recognition runs on the Mac (Apple's on-device transcriber, set to Indian English in `ares/config.py`).

**ARES speaking (TRANSMIT).** `/voice on` reads replies aloud, sentence by sentence, through the `phonon:31m-en` speech model in Ollama (`ollama pull phonon:31m-en`). Code, addresses and tool output are never read out. Esc cuts it off. `/voice fx` lists the voice effects and `/voice fx <name>` switches live; the choice is saved in the state file. `program` (the default) is a channel vocoder (the speech's shape on a fixed-pitch carrier: a monotone program voice); `dry`, `light` and `machine` are filters on the speech model's voice; `grid` is heavier ring modulation with a metallic comb and light bit reduction, and `core` blends the two. Samples: `research/spikes/audio/v2.1/`.

**Speed with voice on.** The speech model runs beside the chat module. In tests on this 8 GB Mac (Dec 2026) neither `qwen3.5:4b` nor `ibm/granite4:3b-h` was evicted by it, with or without extra memory pressure, and both reused their prompt cache. Once, `qwen3.5:4b` with voice on lost its prompt cache without being reloaded, which costs one slow step (about 12 s for a 1,600-token conversation). Each trace step in `~/.ares/traces/` records `load_seconds` (a reload) and `prompt_eval_seconds` (a lost cache) so a slow turn can be told apart.

## Modules

ARES pins every request to an 8,192-token context. What each module is good for, from this harness's own evals:

| Module | Good for | Watch out for |
|---|---|---|
| `qwen3.5:4b` (recommended) | Holds the ARES character best; the better choice for anything with several steps (31% on four-to-ten-step tasks) | Slower and heavier (about 4.2 GB); often writes compound shell commands that need your approval |
| `ibm/granite4:3b-h` | Most reliable at short tasks of one to five steps; fast | Invents content on longer tasks (0% on four-to-ten-step tasks); plainer voice; no reasoning mode |
| `lfm3:1.7b` | Fastest | Weakest at staying in character; searches more than it needs to |
| `phi4-mini:3.8b-q4_K_M` | Chat | Cannot use tools |
| `qwen3:4b`, `lfm2.5-thinking:1.2b-q4_K_M` | — | Always reason: slow (15–55 s per step); lfm2.5-thinking is chat only |
 The TRACE pane on the right is always shown in a window 100 columns or wider (`/trace` hides it): it streams the module's reasoning when reasoning is on, lists each tool step as it happens, and says why nothing is reasoning otherwise (`/think on` engages reasoning where the module has it, at a large cost in speed). `/think on|off` sets reasoning for the module; `/think <question>` reasons for that one message only (on `qwen3.5:4b` that can take a minute or more), shows the reasoning in TRACE and its cost in the stats row, and never reads it aloud. If a module reasons and then gives no answer (a known Ollama issue), ARES says so instead of retrying. `/tools` shows what the current module can do; `/switch model <name>` changes it; `/rescan` reloads the list after `ollama pull`.

## Commands

`/help` lists them. `/compact` frees context in a long conversation: ARES summarises everything except the most recent turns (the last two at least, kept word for word), prints the summary with the before and after sizes so you can check it, and carries on from the summary. It only runs when you ask; if it fails, nothing changes. Measured once on a 4,000-token conversation with five planted facts: `qwen3.5:4b` kept 5 of 5, `ibm/granite4:3b-h` kept 2 of 5 — check the printed summary. Keys: `ctrl+p` prompt, `ctrl+t` modules, `ctrl+r` voice input, `ctrl+l` clear, `esc` interrupt, `ctrl+c` quit. Up and Down in the prompt recall earlier prompts. A multi-line paste is kept whole and shown as a marker such as `[paste 1: 34 lines]`.

Screenshots: `docs/screens/`.

## Saved sessions

Every conversation is saved as it happens to `~/.ares/sessions/` (one file per session; `/clear` starts a new one and keeps the old). At start-up one line names the last session. `/sessions` lists them (`/sessions <words>` filters by what you typed), `/resume <n>` reopens one — the transcript is redrawn from the file, nothing is re-run, and the conversation continues under a freshly built system prompt (so current memories apply). `/sessions delete <n>` or `/sessions delete all` asks for `/yes` first. `/export` writes the current session as Markdown into the sector, through the normal write approval.

**Privacy.** Session files are plain text on this Mac, readable by your user account only (the `~/.ares` folder is 0700 and every file in it 0600, as is the memory file; ARES tightens an older, wider folder when it starts). They hold everything in the conversation, including file contents ARES read and web pages it fetched. Nothing is ever sent anywhere, and no module can read them: ARES's own records are off-limits to its tools, even when the sector is your home folder. Delete them with `/sessions delete`, or remove the folder.

## Where things are kept

- Memories and the last module: `~/.tron_ares_state.json` (shared with version 1).
- Saved sessions, session traces and long command output: `~/.ares/`.
- Set `ARES_HOME` to keep all of that somewhere else.

## Development

```bash
python3 -m pytest            # offline suite, no model needed
python3 -m pytest -m live    # short checks against a real model
python3 -m evals.run --model qwen3.5:4b --k 3 && python3 -m evals.report   # results in evals/RESULTS.md
```

Set `ARES_HOME` to a scratch folder when running any of these, so they never touch your real memories.
