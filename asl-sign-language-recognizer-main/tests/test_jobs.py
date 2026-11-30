from unittest.mock import patch

from ml.io import write_json
from ml.jobs import start_training, status


def test_status_does_not_report_dead_worker_as_running(tmp_path):
    write_json(tmp_path / "job.json", {"state": "running", "pid": 999999})
    with patch("ml.offline.jobs.os.kill", side_effect=ProcessLookupError):
        assert status(tmp_path)["job"]["state"] == "stopped_without_completion_record"


def test_background_launch_uses_argument_vector_and_records_log_path(tmp_path):
    with patch("ml.offline.jobs.subprocess.Popen") as spawn:
        spawn.return_value.pid = 123
        result = start_training("manifest with spaces.json", tmp_path)
    args = spawn.call_args.args[0]
    assert args[1:3] == ["-m", "ml.jobs"]
    assert args[3].endswith("manifest with spaces.json")
    assert spawn.call_args.kwargs["start_new_session"] is True
    assert result["pid"] == 123
