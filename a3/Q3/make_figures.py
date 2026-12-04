#!/usr/bin/env python3
"""Render the captured BFS output as terminal-style PNG images.

This container has Python but no matplotlib or Pillow, so the script uses
ffmpeg's drawtext filter. It reads the text from results/run_<input>.txt and
never embeds the captured output in the script.
"""

from pathlib import Path
import math
import shutil
import subprocess


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def monospace_font() -> str:
    fc_match = shutil.which("fc-match")
    if fc_match:
        font = subprocess.check_output(
            [fc_match, "-f", "%{file}", "monospace"], text=True
        ).strip()
        if font:
            return font
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
    ):
        if Path(candidate).is_file():
            return candidate
    raise RuntimeError("No monospace font found; install one or provide fc-match.")


def render(input_name: str, font: str) -> Path:
    source = RESULTS / f"run_{input_name}.txt"
    text = source.read_text(encoding="utf-8").rstrip("\n")
    lines = text.splitlines()
    if not lines:
        raise RuntimeError(f"{source} is empty")

    font_size = 26
    char_width = math.ceil(font_size * 0.85)
    width = max(760, max(len(line) for line in lines) * char_width + 80)
    line_height = 42
    height = 112 + len(lines) * line_height + 24
    output_dir = RESULTS / "screenshots"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"q3_output_{input_name}.png"

    filter_graph = (
        f"color=c=0x10151c:s={width}x{height}:r=1[bg];"
        "[bg]"
        "drawbox=x=0:y=0:w=iw:h=64:color=0x1d2733:t=fill,"
        "drawbox=x=24:y=25:w=14:h=14:color=0xff5f57:t=fill,"
        "drawbox=x=48:y=25:w=14:h=14:color=0xfebc2e:t=fill,"
        "drawbox=x=72:y=25:w=14:h=14:color=0x28c840:t=fill,"
        f"drawtext=fontfile='{font}':text='./bfs {input_name}':"
        "fontcolor=0xf4f7fb:fontsize=23:x=104:y=18,"
        f"drawtext=fontfile='{font}':textfile='{source}':"
        "fontcolor=0xd7e0ea:fontsize=26:x=32:y=90:line_spacing=12[out]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x10151c:s={width}x{height}:r=1",
            "-filter_complex",
            filter_graph,
            "-map",
            "[out]",
            "-frames:v",
            "1",
            str(output),
        ],
        check=True,
    )
    return output


def main() -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg with the drawtext filter is required.")
    font = monospace_font()
    for input_name in ("grid", "rmat"):
        output = render(input_name, font)
        print(f"wrote {output.relative_to(ROOT)} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
