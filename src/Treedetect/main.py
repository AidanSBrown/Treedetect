"""
Treedetect command-line interface.

Seven tasks, each a subcommand (heavy deps are imported lazily inside each handler,
so `treedetect -h` stays fast):

  predict   tile  -> labeled crown-boxes CSV (+ optional annotated image)
  georef    pixel boxes + tile (+ DEM / CHM / marsh rasters) -> georeferenced, attributed, filtered crowns
  run       a whole multi-site, multi-year run from one TOML config (predict -> georef -> track)
  train     annotations -> a trained live/dead detector (.pth)
  sam       predictions CSV + tile -> per-crown area CSV + crown-mask shapefile
  track     per-year prediction CSVs -> per-tree tracks / transition tables
  evaluate  a detector's box recall / precision against test annotations

Run `treedetect <command> -h` for the arguments of each.
"""
import argparse
import os
import sys

DEFAULT_SAM = "models/sam_vit_h.pth"                      # relative to the working directory

# Detector + crop-classifier weights on Hugging Face (used when paths aren't given to `predict`)
from .weights import FILES as HF_FILES  # noqa: E402
from .weights import REPO as HF_REPO  # noqa: E402


def _check_inputs(**paths):
    """Stop with one line if a given input path is missing, before any model is loaded or downloaded."""
    for name, path in paths.items():
        if path and not os.path.exists(path):
            sys.exit(f"treedetect: {name} not found: {path}")


def _resolve_weight(kind, path):
    """Return an explicit weight path, or download that generation from Hugging Face.

    A failed download (offline, a network error, access refused) stops with one line that names the file and the
    flag to pass instead, rather than a traceback from huggingface_hub."""
    if path:
        if not os.path.exists(path):
            sys.exit(f"treedetect: {kind} weights not found: {path}")
        return path
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError

    from .weights import download

    print(f"[weights] {kind}: none given -> downloading {HF_REPO}/{HF_FILES[kind]}")
    flag = {"live": "--livemodel", "dead": "--deadmodel", "crop": "--cropmodel"}[kind]
    try:
        return download(kind)
    except GatedRepoError:
        reason = (f"https://huggingface.co/{HF_REPO} requires access approval; open it, accept the terms, "
                  f"then run `hf auth login`")
    except LocalEntryNotFoundError:
        reason = "no network connection and no cached copy"
    except HfHubHTTPError as e:
        reason = f"download refused ({e.response.status_code if e.response is not None else 'HTTP error'})"
    sys.exit(f"treedetect: could not download the {kind} weights ({HF_REPO}/{HF_FILES[kind]}): {reason}. "
             f"Or pass a local file with {flag}.")


# --------------------------------------------------------------------------- #
# Command handlers
# --------------------------------------------------------------------------- #
def cmd_predict(args):
    """Tile -> labeled crown boxes. Weights default to the 2026 models on Hugging Face."""
    from PIL import Image

    from . import liveanddeadmodels as mort

    _check_inputs(image=args.image_path, live_weights=args.livemodel, dead_weights=args.deadmodel,
                  crop_weights=args.cropmodel)
    predictor = mort.MortalityPrediction(
        livemodel=_resolve_weight("live", args.livemodel),
        deadmodel=_resolve_weight("dead", args.deadmodel),
        cropmodel=_resolve_weight("crop", args.cropmodel),
        workers=args.workers)

    stem = os.path.splitext(args.image_path)[0]
    out_csv = args.output or f"{stem}_predictions.csv"

    if args.plot:
        figure = predictor.predict(tile_path=args.image_path, return_imageplot=True, andsave=out_csv)
        out_png = f"{stem}_predictions.png"
        Image.fromarray(figure).save(out_png)
        print(f"annotated image -> {out_png}\npredictions      -> {out_csv}")
    else:
        df = predictor.predict(tile_path=args.image_path, return_imageplot=False)
        df.to_csv(out_csv, index=False)
        print(f"{len(df)} crowns -> {out_csv}")


def cmd_georef(args):
    """Pixel boxes -> projected boxes with elevation, height, Z*, marsh distance, then the marsh / plot filters."""
    from .pipeline import georeference_site_year

    datums = {args.site: (args.msl, args.mhw)} if args.msl is not None and args.mhw is not None else None
    rules = []
    if args.marsh:
        rules.append({"kind": "marsh", "reason": "marsh", "layer": (args.marsh, args.marsh_kind, args.marsh_value)})
    if args.exclusions:
        rules.append({"kind": "exclusion_from_year", "reason": "girdled", "layer": args.exclusions})
    out = args.output or f"{args.site}_{args.year}_full.csv"
    _kept, counts = georeference_site_year(
        args.raw, args.image_path, args.site, args.year, dem=args.dem, chm=args.chm, dtm=args.dtm,
        datums=datums, shrub_h=args.shrub_height, rules=rules, out_csv=out, all_csv=args.all_output)
    print(f"{args.site} {args.year}: {counts} -> {out}")


def cmd_run(args):
    """predict -> georef -> track for every flight in a run config (see Treedetect.runconfig)."""
    from .runconfig import load_run, template_text

    if args.template:
        print(template_text(), end="")
        return
    if not args.config:
        sys.exit("treedetect run: --config is required (write a starting point with: treedetect run --template > sites.toml)")
    _check_inputs(config=args.config)
    run = load_run(args.config)
    steps = [s.strip() for s in args.steps.split(",")]
    only = set(args.only or [])
    flights = [f for f in run.flights if not only or f"{f['site']}_{f['year']}" in only]
    print(f"{len(flights)} flights, steps {steps}, outputs under {run.out}")

    if "predict" in steps:
        from . import liveanddeadmodels as mort

        _check_inputs(**{f"{k}_weights": v for k, v in run.models.items()},
                      **{f"ortho {f['site']} {f['year']}": f["ortho"] for f in flights})

        predictor = mort.MortalityPrediction(
            livemodel=_resolve_weight("live", run.models.get("live")),
            deadmodel=_resolve_weight("dead", run.models.get("dead")),
            cropmodel=_resolve_weight("crop", run.models.get("crop")), workers=args.workers)
        for f in flights:
            out = run.raw_csv(f["site"], f["year"])
            if os.path.exists(out) and not args.force:
                print(f"{f['site']} {f['year']}: {out} exists, skipped (--force to redo)")
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            df = predictor.predict(tile_path=f["ortho"], return_imageplot=False)
            df.assign(site=f["site"], data_year=f["year"], tile=f["ortho"]).to_csv(out, index=False)
            print(f"{f['site']} {f['year']}: {len(df)} crowns -> {out}")

    if "georef" in steps:
        from .pipeline import run_site_years

        jobs = [j for j in run.georef_jobs(flights) if os.path.exists(j["raw"])]
        missing = len(flights) - len(jobs)
        if missing:
            print(f"{missing} flight(s) have no raw predictions yet; run the predict step first")
        log = run_site_years(jobs, workers=args.workers or 4)
        print(log.to_string(index=False))
        os.makedirs(run.out, exist_ok=True)
        log.to_csv(os.path.join(run.out, "georef_log.csv"), index=False)

    if "track" in steps:
        from . import treetrack

        base = os.path.join(run.out, "predictions", "full")
        site_files = treetrack.discover_site_files(base) if os.path.isdir(base) else {}
        os.makedirs(run.tracked_dir(), exist_ok=True)
        for site, files in sorted(site_files.items()):
            if len(files) < 2:
                print(f"{site}: {len(files)} year(s), nothing to track")
                continue
            site_id, out_path, n = treetrack.process_site(site, files, run.tracked_dir())
            print(f"{site_id}: {n} tracked rows -> {out_path}")


def cmd_train(args):
    """Train a live or dead DeepForest detector from annotation CSVs -> .pth in <output_dir>/models."""
    from . import liveanddeadmodels as mort

    if args.modeltype == "live":
        Model, defaults = mort.LiveModel, {"batch": 32, "epochs": 20, "name": "livemodel", "patience": 5}
    else:
        Model, defaults = mort.DeadModel, {"batch": 16, "epochs": 50, "name": "deadmodel", "patience": 20}

    batch    = args.batch_size if args.batch_size is not None else defaults["batch"]
    epochs   = args.max_epochs if args.max_epochs is not None else defaults["epochs"]
    run_name = args.run_name   if args.run_name   is not None else defaults["name"]
    patience = args.patience   if args.patience   is not None else defaults["patience"]

    model = Model(model=args.model, workers=args.workers) if args.model else Model(workers=args.workers)

    kwargs = {"csv_annotations": args.csv_file, "validation_path": args.val_file,
                  "max_epochs": epochs, "run_name": run_name, "output_dir": args.output_dir,
                  "patience": patience, "trainingparameters": {"batch_size": batch, "epochs": epochs}}
    if args.modeltype == "dead":
        kwargs["train_score_thresh"] = args.train_score_thresh

    best = model.train(**kwargs)
    print(f"training done. best checkpoint: {best}\nweights in: {os.path.join(args.output_dir, 'models')}")


def cmd_sam(args):
    """Predictions CSV + tile -> per-crown area (writes <csv>_crown_areas_val.csv) + crown-mask shapefile."""
    from . import SAM

    shp = args.shapefile_outpath or f"{os.path.splitext(args.csv_path)[0]}_crowns.shp"
    df = SAM.process_sam1_crowns_chipped(
        csv_path=args.csv_path, image_path=args.image_path, shapefile_outpath=shp,
        model_path=args.model_path, model_type=args.model_type,
        context_buffer_meters=args.context_buffer)
    n = int(df["crown_area_sqm"].notna().sum())
    print(f"crown areas for {n} crowns "
          f"(mean {df['crown_area_sqm'].mean():.2f} m^2)\n"
          f"  areas CSV -> {args.csv_path.replace('.csv', '_crown_areas_val.csv')}\n"
          f"  shapefile -> {shp}")


def cmd_track(args):
    """Track trees across per-year '{site}_YYYY_full.csv' files -> {site}_tracked_trees.csv."""
    from . import treetrack

    kw = {"pattern": args.pattern} if args.pattern else {}
    site_files = treetrack.discover_site_files(args.base_dir, **kw)
    if not site_files:
        print(f"no '{{id}}_YYYY_full.csv' files found under {args.base_dir}")
        return
    out_dir = args.output_dir or args.base_dir
    os.makedirs(out_dir, exist_ok=True)

    sites = [args.site] if args.site else sorted(site_files)
    for s in sites:
        if s not in site_files:
            print(f"site '{s}' not found (discovered: {', '.join(sorted(site_files))})")
            continue
        site_id, out_path, n = treetrack.process_site(s, site_files[s], out_dir)
        print(f"{site_id}: {n} tracked rows -> {out_path}")


def cmd_evaluate(args):
    """Box recall / precision of a live or dead detector against one or more test annotation CSVs."""
    from . import liveanddeadmodels as mort

    Model = mort.LiveModel if args.modeltype == "live" else mort.DeadModel
    model = Model(model=args.model, workers=0)
    results = model.evaluate(testfile_list=args.testfile, iou_threshold=args.iou)
    print("evaluation:", results)


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(prog="treedetect", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", title="commands")

    # predict -----------------------------------------------------------------
    pr = sub.add_parser("predict", help="tile -> labeled crown-boxes CSV (+ optional image)")
    pr.add_argument("--image_path", required=True, help="path to the orthomosaic tile (.tif)")
    pr.add_argument("--output", help="output CSV path (default: <tile>_predictions.csv)")
    pr.add_argument("--livemodel", help="live detector .pth (default: download 2026 from HF)")
    pr.add_argument("--deadmodel", help="dead detector .pth (default: download 2026 from HF)")
    pr.add_argument("--cropmodel", help="Alive/Dead crop classifier .ckpt (default: download from HF)")
    pr.add_argument("--plot", action="store_true", help="also save an annotated image of the predictions")
    pr.add_argument("--workers", type=int, default=0, help="CPU dataloader workers (default 0)")
    pr.set_defaults(func=cmd_predict)

    # georef ------------------------------------------------------------------
    ge = sub.add_parser("georef", help="pixel boxes + tile -> georeferenced, attributed, filtered crowns CSV")
    ge.add_argument("--raw", required=True, help="predictions CSV from `predict` (pixel xmin/ymin/xmax/ymax)")
    ge.add_argument("--image_path", required=True, help="the orthomosaic the boxes were detected on")
    ge.add_argument("--site", required=True, help="site id, e.g. pc")
    ge.add_argument("--year", required=True, type=int, help="flight year")
    ge.add_argument("--dem", help="bare-earth DEM (m) -> elevation")
    ge.add_argument("--chm", help="canopy-height raster (CHM or floor-to-zero DSM) -> canopy_height, veg_class")
    ge.add_argument("--dtm", help="distance-to-marsh raster (m) -> marsh_dist")
    ge.add_argument("--msl", type=float, help="site mean sea level (m, the DEM's datum) for Z*")
    ge.add_argument("--mhw", type=float, help="site mean high water (m, the DEM's vertical datum) for Z*; without --msl/--mhw, built-in values cover pc gi ms mb mn di, other sites get no Z*")
    ge.add_argument("--shrub_height", type=float, default=10.0, help="height (m) below which a crown is a shrub (default 10)")
    ge.add_argument("--marsh", help="mapped marsh: polygon file, or a raster with --marsh_kind raster_eq --marsh_value V")
    ge.add_argument("--marsh_kind", choices=["polygon", "raster_eq"], default="polygon")
    ge.add_argument("--marsh_value", type=float, default=None, help="raster value meaning marsh (raster_eq)")
    ge.add_argument("--exclusions", help="polygons with an exclu_yr field (girdling / experimental plots)")
    ge.add_argument("--output", help="kept crowns CSV (default: {site}_{year}_full.csv)")
    ge.add_argument("--all_output", help="optional CSV of every crown with its filter reason")
    ge.set_defaults(func=cmd_georef)

    # run ---------------------------------------------------------------------
    rn = sub.add_parser("run", help="predict -> georef -> track for every flight in a TOML run config")
    rn.add_argument("--config", help="run config TOML; start from the template: treedetect run --template > sites.toml")
    rn.add_argument("--template", action="store_true", help="print the run-config template and exit")
    rn.add_argument("--steps", default="predict,georef,track", help="comma-separated subset of predict,georef,track")
    rn.add_argument("--only", nargs="*", help="restrict to these flights, e.g. pc_2025 mn_2026")
    rn.add_argument("--workers", type=int, default=0, help="dataloader workers for predict; processes for georef (default 4)")
    rn.add_argument("--force", action="store_true", help="redo predictions that already exist")
    rn.set_defaults(func=cmd_run)

    # train -------------------------------------------------------------------
    tr = sub.add_parser("train", help="train a live/dead detector -> .pth")
    tr.add_argument("--modeltype", choices=["live", "dead"], default="live")
    tr.add_argument("--csv_file", required=True, help="training annotations CSV")
    tr.add_argument("--val_file", help="validation annotations CSV (needed for best-checkpoint saving)")
    tr.add_argument("--model", help="existing .pth to continue training from (else DeepForest release)")
    tr.add_argument("--workers", type=int, default=0, help="CPU dataloader workers (match SLURM --cpus-per-task)")
    tr.add_argument("--batch_size", type=int, default=None, help="default 32 live / 16 dead")
    tr.add_argument("--max_epochs", type=int, default=None, help="default 20 live / 50 dead (early-stops on map_50)")
    tr.add_argument("--patience", type=int, default=None, help="early-stopping patience (default 5 live / 20 dead)")
    tr.add_argument("--run_name", default=None, help="unique run name for checkpoint/log files")
    tr.add_argument("--output_dir", default=".", help="root for the models/ and logs/ this run writes")
    tr.add_argument("--train_score_thresh", type=float, default=0.1, help="dead only: training score_thresh")
    tr.set_defaults(func=cmd_train)

    # sam ---------------------------------------------------------------------
    sa = sub.add_parser("sam", help="predictions CSV + tile -> crown areas + mask shapefile")
    sa.add_argument("--csv_path", required=True, help="predictions CSV (xmin/ymin/xmax/ymax boxes)")
    sa.add_argument("--image_path", required=True, help="orthomosaic tile the boxes came from")
    sa.add_argument("--model_path", default=DEFAULT_SAM,
                    help=f"SAM checkpoint from the official repo (default: {DEFAULT_SAM}, relative to the working directory)")
    sa.add_argument("--model_type", default="vit_h", help="SAM architecture (default vit_h)")
    sa.add_argument("--shapefile_outpath", help="crown-mask shapefile out (default: <csv>_crowns.shp)")
    sa.add_argument("--context_buffer", type=float, default=2.0, help="metres of context around each box (default 2.0)")
    sa.set_defaults(func=cmd_sam)

    # track -------------------------------------------------------------------
    tk = sub.add_parser("track", help="per-year prediction CSVs -> per-tree tracks")
    tk.add_argument("--base_dir", required=True,
                    help="dir of '{site}_YYYY.csv' detection files (flat or in per-site subfolders; '_full' optional)")
    tk.add_argument("--site", help="track only this site id (default: every site discovered)")
    tk.add_argument("--output_dir", help="where to write {site}_tracked_trees.csv (default: --base_dir)")
    tk.add_argument("--pattern", help="advanced: custom filename regex with named groups 'site' and 'year'")
    tk.set_defaults(func=cmd_track)

    # evaluate ----------------------------------------------------------------
    ev = sub.add_parser("evaluate", help="box recall/precision of a detector vs test annotations")
    ev.add_argument("--modeltype", choices=["live", "dead"], default="live")
    ev.add_argument("--model", required=True, help="detector .pth to evaluate")
    ev.add_argument("--testfile", nargs="+", required=True, help="one or more ground-truth annotation CSVs")
    ev.add_argument("--iou", type=float, default=0.4, help="IoU threshold for a match (default 0.4)")
    ev.set_defaults(func=cmd_evaluate)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not getattr(args, "func", None):
        parser.print_help()
        return
    args.func(args)


if __name__ == "__main__":
    main()
