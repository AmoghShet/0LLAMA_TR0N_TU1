"""V2.2 A2: write_file may replace an existing file only if this conversation read or wrote it."""
from __future__ import annotations


from ares.agent import Conversation
from ares.permissions import Approval
from tests.helpers import RecordingIO
from tests.test_tools import box, policy, use  # noqa: F401 - policy is a fixture


def yes():
    return RecordingIO(approvals=[Approval("yes")] * 5)


def test_new_files_need_no_read(policy, workspace):
    io = yes()
    assert use(box(policy), "write_file", io=io, path="new.md", content="x\n")[0] == "ran"


def test_an_unread_existing_file_is_refused_before_any_approval(policy, workspace):
    (workspace / "config.ini").write_text("[server]\nhost = grid\nport = 8443\n")
    io = yes()
    outcome, text = use(box(policy), "write_file", io=io, path="config.ini", content="port = 9090\n")
    assert outcome == "refused" and io.requests == []
    assert "has not been read in this session" in text and "edit_file" in text
    assert (workspace / "config.ini").read_text().startswith("[server]")


def test_read_then_write_is_allowed(policy, workspace):
    (workspace / "config.ini").write_text("port = 8443\n")
    conv, toolbox = Conversation("S", "S"), box(policy)
    assert use(toolbox, "read_file", conv=conv, path="config.ini")[0] == "ran"
    io = yes()
    assert use(toolbox, "write_file", io=io, conv=conv, path="config.ini", content="port = 9090\n")[0] == "ran"
    assert io.requests[0].action == "replace a file" and "-port = 8443" in io.requests[0].diff


def test_a_read_stops_counting_when_the_file_changes_on_disk(policy, workspace):
    target = workspace / "log.md"
    target.write_text("one\n")
    conv, toolbox = Conversation("S", "S"), box(policy)
    use(toolbox, "read_file", conv=conv, path="log.md")
    target.write_text("one\ntwo, added by someone else\n")
    outcome, text = use(toolbox, "write_file", io=yes(), conv=conv, path="log.md", content="one\n")
    assert outcome == "refused" and "two, added" in target.read_text()


def test_a_read_stops_counting_when_its_result_is_masked(policy, workspace):
    (workspace / "big.md").write_text("line\n" * 100)
    conv, toolbox = Conversation("S", "S"), box(policy)
    _, text = use(toolbox, "read_file", conv=conv, path="big.md")
    conv.add({"role": "tool", "tool_name": "read_file", "content": text})  # the agent appends it here
    for i in range(2):
        conv.add({"role": "tool", "tool_name": "read_file", "content": f"other output {i} " * 40})
    assert conv.mask_old_tool_results()
    assert use(toolbox, "write_file", io=yes(), conv=conv, path="big.md", content="x\n")[0] == "refused"


def test_a_read_stops_counting_after_the_history_is_replaced(policy, workspace):
    (workspace / "notes.md").write_text("keep\n")
    conv, toolbox = Conversation("S", "S"), box(policy)
    use(toolbox, "read_file", conv=conv, path="notes.md")
    conv.replace_messages([])  # /compact, and /resume, rebuild the history this way
    assert use(toolbox, "write_file", io=yes(), conv=conv, path="notes.md", content="x\n")[0] == "refused"


def test_files_ares_wrote_or_edited_may_be_replaced(policy, workspace):
    (workspace / "todo.md").write_text("- calibrate\n")
    conv, toolbox = Conversation("S", "S"), box(policy)
    assert use(toolbox, "write_file", io=yes(), conv=conv, path="made.md", content="a\n")[0] == "ran"
    assert use(toolbox, "write_file", io=yes(), conv=conv, path="made.md", content="b\n")[0] == "ran"
    # edit_file is unchanged (it needs the exact text) and counts as ARES's own write afterwards
    assert use(toolbox, "edit_file", io=yes(), conv=conv, path="todo.md", old="- calibrate", new="- check")[0] == "ran"
    assert use(toolbox, "write_file", io=yes(), conv=conv, path="todo.md", content="- done\n")[0] == "ran"


def test_a_new_conversation_starts_empty(policy, workspace):
    (workspace / "a.md").write_text("a\n")
    toolbox = box(policy)
    first = Conversation("S", "S")
    use(toolbox, "read_file", conv=first, path="a.md")
    assert use(toolbox, "write_file", io=yes(), conv=Conversation("S", "S"), path="a.md", content="b\n")[0] == "refused"
