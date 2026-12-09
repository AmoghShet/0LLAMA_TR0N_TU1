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

The approval screen shows the exact command or path. Type `/yes` to allow it once, `/no [reason]` to refuse and let ARES try something else, or press Esc to refuse and stop. For reads, `/always` remembers that exact request until you quit.

Things to know before trusting it:

- ARES never writes outside the workspace, into any `.git` folder, or into its own files. If you start it in your home folder, the write and shell tools stay off.
- The read-only command list is a convenience, **not a security boundary**: it decides what you are asked about. Known gap: a `clean` filter configured in a repository can still run when ARES runs `git diff` without asking.
- A small local model is good at short tasks (one to five steps) with you watching. It is not reliable for long unattended work. A turn stops after 8 tool steps.
- Output longer than a screenful is saved under `~/.ares/spill/` and ARES is told where.

## Modules

ARES pins every request to an 8,192-token context. The recommended module is `qwen3.5:4b`. `/tools` shows what the current module can do; `/switch model <name>` changes it; `/rescan` reloads the list after `ollama pull`.

## Commands

`/help` lists them. Keys: `ctrl+p` prompt, `ctrl+t` modules, `ctrl+l` clear, `esc` interrupt, `ctrl+c` quit. Up and Down in the prompt recall earlier prompts. A multi-line paste is kept whole and shown as a marker such as `[paste 1: 34 lines]`.

Screenshots: `docs/screens/`.

## Where things are kept

- Memories and the last module: `~/.tron_ares_state.json` (shared with version 1).
- Session traces and long command output: `~/.ares/`.
- Set `ARES_HOME` to keep all of that somewhere else.

## Development

```bash
python3 -m pytest            # offline suite, no model needed
python3 -m pytest -m live    # short checks against a real model
```
