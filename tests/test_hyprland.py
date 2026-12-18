"""Tests for finding and reading the Hyprland session."""

from wingsuit.hyprland import find_socket_directory


def test_find_socket_directory_reads_the_lock_file_when_the_signature_is_missing(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    for name, socket in (("aaa", "wayland-7"), ("bbb", "wayland-1")):
        (tmp_path / "hypr" / name).mkdir(parents=True)
        (tmp_path / "hypr" / name / "hyprland.lock").write_text(f"123\n{socket}\n")
    assert find_socket_directory(runtime=str(tmp_path), display="wayland-1") == str(tmp_path / "hypr" / "bbb")
