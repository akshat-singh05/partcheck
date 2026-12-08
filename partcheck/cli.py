"""Command line interface: ``python -m partcheck run --config configs/sample_00.yaml --out outputs``."""

from __future__ import annotations

import csv
import glob
import json
import logging
import sys
import time
from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from partcheck import report, stress, viz
from partcheck.config import Config, discover_samples, load_config
from partcheck.io import load_rgb
from partcheck.pipeline import CAD_ONLY, GOLDEN, Inspection, Inspector

for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Verify that the parts of a CAD model are present (and in place) in photos of the real part.")
console = Console()


class Mode(str, Enum):
    golden = GOLDEN
    cad_only = CAD_ONLY


ConfigOpt = Annotated[Optional[Path], typer.Option("--config", "-c", help="Sample YAML file.")]
DataOpt = Annotated[Optional[Path], typer.Option("--data-dir", help="Folder to auto-discover samples in.")]
VerboseOpt = Annotated[bool, typer.Option("--verbose", "-v", help="Log every pipeline step.")]


def _logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(name)s: %(message)s",
                        handlers=[RichHandler(console=console, show_path=False, show_time=False)])


def _configs(config: Path | None, data_dir: Path | None) -> list[Config]:
    if (config is None) == (data_dir is None):
        raise typer.BadParameter("give exactly one of --config or --data-dir")
    if config is not None:
        return [load_config(config)]
    samples = discover_samples(data_dir)
    if not samples:
        raise typer.BadParameter(f"no sample found in {data_dir} (see README for the file naming)")
    return [Config(sample=s) for s in samples]


def _expand(patterns: list[str]) -> list[Path]:
    """Expand wildcards ourselves (PowerShell does not)."""
    paths: list[Path] = []
    for pattern in patterns:
        hits = sorted(glob.glob(pattern))
        if not hits:
            raise typer.BadParameter(f"no file matches '{pattern}'")
        paths.extend(Path(h) for h in hits)
    return paths


@app.command()
def run(
    config: ConfigOpt = None,
    data_dir: DataOpt = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output folder.")] = Path("outputs"),
    reference: Annotated[Optional[Path], typer.Option(help="Golden photo (overrides the config).")] = None,
    test: Annotated[Optional[list[str]], typer.Option(help="Test photo(s) or wildcard; repeatable.")] = None,
    mode: Annotated[Mode, typer.Option(help="golden: compare with a known-good photo; cad_only: CAD alone.")]
    = Mode.golden,
    threshold: Annotated[Optional[float], typer.Option(min=0.0, max=1.0, help="Presence threshold.")] = None,
    deep: Annotated[bool, typer.Option(help="Add ResNet-18 feature similarity (needs the deep extra).")] = False,
    images: Annotated[bool, typer.Option(help="Write the annotated figures.")] = True,
    full_res: Annotated[bool, typer.Option(help="Also write full-resolution copies of the figures.")] = False,
    width: Annotated[int, typer.Option(help="Width of the figures in pixels.")] = 2000,
    verbose: VerboseOpt = False,
) -> None:
    """Inspect one golden photo plus any number of test photos and write figures and reports."""
    _logging(verbose)
    configs = _configs(config, data_dir)
    for cfg in configs:
        if reference is not None:
            cfg.sample.reference = reference.resolve()
        if threshold is not None:
            cfg.scoring.threshold = threshold
        tests = _expand(test) if test else cfg.sample.tests
        if not tests:
            raise typer.BadParameter(f"sample '{cfg.sample.name}' has no test photo; use --test")
        sample_mode = mode.value
        if sample_mode == GOLDEN and cfg.sample.reference is None:
            console.print(f"[yellow]{cfg.sample.name}: no golden photo, using CAD-only mode[/]")
            sample_mode = CAD_ONLY
        base = out / cfg.sample.name if len(configs) > 1 else out
        if sample_mode == CAD_ONLY:
            base = base / "cad_only"

        start = time.perf_counter()
        inspector = Inspector(cfg, mode=sample_mode, deep=deep)
        inspections: list[Inspection] = []
        for path in tests:
            inspection = inspector.inspect(load_rgb(path), path.name)
            inspections.append(inspection)
        analysed = time.perf_counter() - start

        for inspection in inspections:
            folder = base / Path(inspection.image_name).stem
            report.write_json(inspection, folder / "report.json")
            report.write_csv([inspection], folder / "report.csv")
            if images:
                viz.render_all(inspection, folder, width=width, full_res=full_res)
            report.print_inspection(inspection, console)
        report.write_csv(inspections, base / "summary.csv")
        (base / "summary.json").write_text(json.dumps(
            {"sample": cfg.sample.name, "mode": sample_mode, "margins": report.margins(inspections),
             "images": {i.image_name: i.counts() for i in inspections}}, indent=2), encoding="utf-8")
        if images and sample_mode == GOLDEN:
            debug = base / "debug"
            debug.mkdir(parents=True, exist_ok=True)
            viz.mask_overlay(inspector.reference.rgb, inspections[0], width).save(debug / "mask_overlay.png")
        report.print_batch(inspections, console)
        console.print(f"Analysed {len(inspections)} photo(s) in {analysed:.1f} s "
                      f"(+{time.perf_counter() - start - analysed:.1f} s writing). Results in [bold]{base}[/]")


@app.command()
def parts(config: ConfigOpt = None, data_dir: DataOpt = None, verbose: VerboseOpt = False) -> None:
    """Show what each stencil value looks like from this view (no photo analysis)."""
    _logging(verbose)
    for cfg in _configs(config, data_dir):
        inspector = Inspector(cfg, mode=CAD_ONLY)
        table = Table(title=f"{cfg.sample.name}: parts seen from this view", title_justify="left")
        for name in ("Stencil", "CAD name", "Display name", "Mask px", "Cleaned px", "Centroid", "Evaluable"):
            table.add_column(name, justify="right" if "px" in name or name == "Stencil" else "left")
        for part in inspector.cad_parts:
            centroid = f"{part.centroid[0]:.0f}, {part.centroid[1]:.0f}" if part.centroid else "-"
            table.add_row(str(part.stencil), part.name, part.display_name, str(part.raw_px), str(part.visible_px),
                          centroid, "yes" if part.evaluable else f"[dim]no: {part.reason}[/]")
        console.print(table)


@app.command("stress-test")
def stress_test(
    config: Annotated[Path, typer.Option("--config", "-c", help="Sample YAML file.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output folder.")] = Path("outputs"),
    mode: Annotated[Mode, typer.Option()] = Mode.golden,
    verbose: VerboseOpt = False,
) -> None:
    """Perturb the test photos (light, noise, blur, camera motion) and count changed decisions."""
    _logging(verbose)
    cfg = load_config(config)
    inspector = Inspector(cfg, mode=mode.value)
    images = {p.name: load_rgb(p) for p in cfg.sample.tests}
    rows = stress.run_stress(inspector, images, progress=lambda label: console.print(f"[dim]{label}…[/]"))
    table = Table(title=f"Robustness ({mode.value}): decisions changed by each perturbation", title_justify="left")
    for name in ("Perturbation", "Decisions", "Verdict changes", "...of which flagged for review",
                 "Location-flag changes"):
        table.add_column(name, justify="left" if name == "Perturbation" else "right")
    for row in rows:
        table.add_row(row["perturbation"], str(row["decisions"]), str(row["verdict_changes"]),
                      str(row["changes_flagged_for_review"]), str(row["location_flag_changes"]))
    console.print(table)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"robustness_{mode.value}.csv"
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    console.print(f"Written to [bold]{target}[/]")
