#!/usr/bin/env python
r"""Check figure text for clipping and overlapping bounding boxes.

check_text(fig, name) raises SystemExit on a detected defect. With
fail=False it reports the findings and returns them without stopping.
Bounding-box checks supplement visual inspection of the rendered figure."""
import itertools
import matplotlib.text


def _visible_texts(fig):
    out = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        if t.figure is not fig:
            continue
        out.append(t)
    return out


def check_text(fig, name, fail=True, tol=0.25, log=print):
    """Report every text artist outside the canvas or overlapping another; tol in points of allowed excursion."""
    fig.canvas.draw()  # lay out every offset box (legends, titles) before reading extents
    renderer = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    px = fig.dpi / 72.0 * tol
    boxes = []
    for t in _visible_texts(fig):
        b = t.get_window_extent(renderer)
        if b.width == 0 or b.height == 0:
            continue
        boxes.append((t, b))
    clipped = [(t, b) for t, b in boxes if b.x0 < -px or b.y0 < -px or b.x1 > W + px or b.y1 > H + px]
    overlaps = []
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
        iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
        if ix > px and iy > px:
            overlaps.append((t1, t2, ix / fig.dpi * 72.0, iy / fig.dpi * 72.0))
    log(f"[extent] {name}: {len(boxes)} text artists on a {W / fig.dpi * 72.0:.1f} x {H / fig.dpi * 72.0:.1f} pt canvas; "
        f"{len(clipped)} outside the canvas, {len(overlaps)} overlapping pairs (tolerance {tol} pt)")
    for t, b in clipped:
        log(f"   CLIPPED {t.get_text()!r}: x {b.x0 / fig.dpi * 72:.1f}..{b.x1 / fig.dpi * 72:.1f}, "
            f"y {b.y0 / fig.dpi * 72:.1f}..{b.y1 / fig.dpi * 72:.1f} pt")
    for t1, t2, ix, iy in overlaps:
        log(f"   OVERLAP {t1.get_text()!r} with {t2.get_text()!r}: {ix:.1f} x {iy:.1f} pt")
    ok = not clipped and not overlaps
    if fail and not ok:
        raise SystemExit(f"{name}: text cut off or overlapping (see the extent report above)")
    return {"name": name, "artists": len(boxes), "clipped": [t.get_text() for t, _ in clipped],
            "overlaps": [(a.get_text(), b.get_text(), round(ix, 1), round(iy, 1)) for a, b, ix, iy in overlaps], "ok": ok}
