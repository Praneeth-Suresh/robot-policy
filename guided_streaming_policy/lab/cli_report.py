"""Create portable offline comparison reports."""

from pathlib import Path

from guided_streaming_policy.lab import adapters, media, report

__all__ = ["report_file"]


def report_file(compare_path: Path, gate_path: Path | None, out: Path | None) -> Path:
    """Render the comparison and copy its video assets."""
    comparison = report.load_result(compare_path)
    result = report.load_result(gate_path, gate_result=True) if gate_path is not None else None
    directory = out if out is not None else Path("out/report") / comparison["comparison"]["name"]
    portable = media.PortableMedia(directory)
    page = report.render_report(
        comparison, result, base_dir=compare_path.parent, media_uri=portable.uri
    )
    portable.copy()
    output = directory / "report.html"
    adapters.write_report_file(output, page)
    return output
