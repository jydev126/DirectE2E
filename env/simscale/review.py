"""Human review of recovery0-32. Keys remain stable across archive repacking."""

FLAGS = {
    "0003b16849a85b5a-000": "bollard_offset_and_vehicle_smear",  # 01
    "0010f7a3817a5f91-000": "near_vehicle_blur",  # 08
    "001ba5cb35a25d2d-000": "reviewed_subset",  # 12
    "001bbb753c7355eb-000": "vehicle_smear",  # 13
    "001c60ae70df5758-000": "reviewed_subset",  # 15
    "0022afe091205437-000": "reviewed_subset",  # 19
    "002aaade93695127-000": "reviewed_subset",  # 22
    "0034182453455593-000": "vehicle_smear",  # 30
}
ANOMALIES = set(FLAGS.values()) - {"reviewed_subset"}


def risk(scene):
    return FLAGS.get(scene, "not_reviewed")


def check_centers():
    """R1 tile audit only. Nearest dark run at manually checked projected centres."""
    from itertools import groupby
    from statistics import median

    from PIL import Image

    from .cache import CHECK, road

    points = {
        "01": [(235, 419), (468, 389), (635, 360), (742, 336)],
        "13": [
            (42, 306),
            (130, 309),
            (239, 311),
            (359, 311),
            (480, 308),
            (588, 302),
            (679, 295),
            (758, 288),
        ],
    }
    root = CHECK / "projections"
    selected = {r["id"] for r in road.read(root / "offsets.json") if r.get("projected")}
    assert set(FLAGS) == selected
    audit = dict(
        tile="R1 800x450",
        method="projected x minus midpoint of nearest dark run, gray <90, width >8",
        review=FLAGS,
    )
    for n, boxes in points.items():
        img = Image.open(root / (n + "-raw.jpg")).convert("L")
        out = []
        for x, y in boxes:
            runs = [
                list(group)
                for dark, group in groupby(range(800), lambda j: img.getpixel((j + 800, y + 450)) < 90)
                if dark
            ]
            pts = [(r[0], r[-1]) for r in runs if len(r) > 8]
            a, c = min(pts, key=lambda p: abs(x - sum(p) / 2))
            out.append(dict(x=x, y=y, span=[a, c], dx=x - (a + c) / 2))
        audit[n] = dict(points=out, median_px=median(r["dx"] for r in out))
        print(n, audit[n]["median_px"])
    road.save(root / "review.json", audit)


if __name__ == "__main__":
    check_centers()
