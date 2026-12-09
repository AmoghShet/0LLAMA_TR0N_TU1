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
| `write_file` | Creates or replaces a file inside the workspace | Always, showing the diff |
| `edit_file` | Replaces one exact piece of text in a file | Always, showing the diff |
| `run_shell` | Runs one command in the workspace (30 s limit) | Unless it is a plain read-only command such as `ls`, `cat`, `grep`, `git status` |
| `web_search` | Searches the web (needs a key, see below) | No — the query is shown |
| `web_fetch` | Reads a web page as text | Unless you typed the address or a search returned it |

The approval screen shows the exact command or path. Type `/yes` to allow it once, `/no [reason]` to refuse and let ARES try something else, or press Esc to refuse and stop. For reads, `/always` remembers that exact request until you quit.

Things to know before trusting it:

- ARES never writes outside the workspace, into any `.git` folder, or into its own files. In your home folder (or `/`) the sector is **READ-ONLY**: the write and shell tools stay off, the header shows `READ-ONLY`, and ARES is told it cannot write. `/sector <folder>` binds a project folder without restarting (it starts a new session; memories are kept); `/sector` alone shows the current one.
- The read-only command list is a convenience, **not a security boundary**: it decides what you are asked about. Known gap: a `clean` filter configured in a repository can still run when ARES runs `git diff` without asking.
- A small local model is good at short tasks (one to five steps) with you watching. It is not reliable for long unattended work. A turn stops after 8 tool steps.
- Output longer than a screenful is saved under `~/.ares/spill/` and ARES is told where.

## Web (UPLINK)

- `/web <query>` searches and answers from the results. With a module that has tools, ARES can also call `web_search` and `web_fetch` by itself.
- Search uses Ollama's hosted search and needs a key: create one at ollama.com (Settings › Keys) and start ARES with `OLLAMA_API_KEY` set. Without it, search is offline and ARES says so at start-up.
- Search and fetch are the only features that send anything off your machine. A search sends the query to ollama.com **without asking**; the exact query is always shown. A page is fetched without asking only if you typed its address or a search returned it; any other address asks first. Addresses on your own machine or local network are refused.
- Web text is passed to the module marked as untrusted data. Pages that need JavaScript return no text.

## Voice

**Speaking to ARES (RECEIVING).** Build the helper once:

```bash
swiftc -O ares/rx/ares_rx.swift -o ares/rx/ares_rx
```

Press `ctrl+r` to start listening and `ctrl+r` again to finish; the text appears in the prompt box as you speak, and nothing is sent until you press Enter. Esc cancels. macOS will ask once to let your terminal app use the microphone. Recognition runs on the Mac (Apple's on-device transcriber, set to Indian English in `ares/config.py`).

**ARES speaking (TRANSMIT).** `/voice on` reads replies aloud, sentence by sentence, through the `phonon:31m-en` speech model in Ollama (`ollama pull phonon:31m-en`). Code, addresses and tool output are never read out. Esc cuts it off. The voice effect is one constant, `VOICE_FX` in `ares/config.py` (`light`, `machine` or `dry`).

## Modules

ARES pins every request to an 8,192-token context. The recommended module is `qwen3.5:4b`. `/tools` shows what the current module can do; `/switch model <name>` changes it; `/rescan` reloads the list after `ollama pull`.

## Commands

`/help` lists them. Keys: `ctrl+p` prompt, `ctrl+t` modules, `ctrl+r` voice input, `ctrl+l` clear, `esc` interrupt, `ctrl+c` quit. Up and Down in the prompt recall earlier prompts. A multi-line paste is kept whole and shown as a marker such as `[paste 1: 34 lines]`.

Screenshots: `docs/screens/`.

## Where things are kept

- Memories and the last module: `~/.tron_ares_state.json` (shared with version 1).
- Session traces and long command output: `~/.ares/`.
- Set `ARES_HOME` to keep all of that somewhere else.

## Development

```bash
python3 -m pytest            # offline suite, no model needed
python3 -m pytest -m live    # short checks against a real model
python3 -m evals.run --model qwen3.5:4b --k 3 && python3 -m evals.report   # results in evals/RESULTS.md
```

Set `ARES_HOME` to a scratch folder when running any of these, so they never touch your real memories.
