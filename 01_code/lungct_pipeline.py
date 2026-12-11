"""
Единая связка: КТ-том → этап 1: детектор кандидатов (том 2 мм) → этап 2: сегментация узла (вырезка 48³, 1 мм) → оценка злокачественности.

Положите рядом: seg_models.py, веса сегментации (unet3d_best.pth / unet3plus_best.pth из ноутбука на банке),
папку детектора (detector_best.pth + detector_config.json из stage1_detector.ipynb),
папку классификатора злокачественности (effb0_fold0..4.pt + calibration.pt).
Предобработка тома — ТА ЖЕ, что в bank_1_build.py: 1×1×1 мм, окно HU [-1000, 400] → uint8, оси (z, y, x). Для этого load_u8() ниже.
Учебная демонстрация, НЕ медицинское изделие.
"""
import json
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from scipy import ndimage as ndi

CROP = 48
MEAN = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]; STD = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]


def _resample(img, interp=None, default=-1024, new=1.0):
    import SimpleITK as sitk
    interp = sitk.sitkLinear if interp is None else interp
    sz, sp = np.array(img.GetSize()), np.array(img.GetSpacing()); nsz = np.maximum(1, np.round(sz * sp / new)).astype(int)
    f = sitk.ResampleImageFilter(); f.SetOutputSpacing((new,) * 3); f.SetSize([int(v) for v in nsz]); f.SetOutputOrigin(img.GetOrigin())
    f.SetOutputDirection(img.GetDirection()); f.SetInterpolator(interp); f.SetDefaultPixelValue(default); return f.Execute(img)


def load_u8(path):
    """Папка с DICOM-серией или файл (.nii/.nii.gz/.mha/.nrrd) → uint8 (z, y, x), 1×1×1 мм, окно HU [-1000, 400] — как в банке."""
    import SimpleITK as sitk
    p = Path(path)
    if p.is_dir():
        r = sitk.ImageSeriesReader(); r.SetFileNames(r.GetGDCMSeriesFileNames(str(p))); img = r.Execute()
    else: img = sitk.ReadImage(str(p))
    hu = sitk.GetArrayFromImage(_resample(img)).astype(np.float32)
    return np.rint((np.clip(hu, -1000, 400) + 1000) / 1400 * 255).astype(np.uint8)


def down2(u8):
    """Уменьшение в 2 раза усреднением блоков 2×2×2 — ТОЧНО как в bank_1_build.py (на этом учился детектор)."""
    z, y, x = (np.array(u8.shape) // 2) * 2
    return np.rint(u8[:z, :y, :x].astype(np.float32).reshape(z // 2, 2, y // 2, 2, x // 2, 2).mean((1, 3, 5))).astype(np.uint8)


def pick_component(mask, centre, max_dist=12.0):
    """Из бинарной маски вырезки выбирает связную компоненту, содержащую центр или ближайшую к нему (не дальше max_dist вокселей)."""
    lab, n = ndi.label(mask)
    if n == 0: return None
    c = tuple(int(round(v)) for v in centre)
    if lab[c] > 0: return lab == lab[c]
    best, bd = None, 1e9
    for i in range(1, n + 1):
        idx = np.argwhere(lab == i); d = float(np.linalg.norm(idx - np.asarray(centre), axis=1).min())
        if d < bd: best, bd = i, d
    return (lab == best) if bd <= max_dist else None


def _starts(L, p, s):
    r = list(range(0, max(L - p, 0) + 1, s))
    if r[-1] != max(L - p, 0): r.append(max(L - p, 0))
    return r


class LungPipeline:
    def __init__(self, seg_weights, seg_thr, mal_dir=None, device=None, filters=None, cat_ch=None, det_dir=None, attr_dir=None):
        """seg_weights: {'unet3d': 'путь.pth', 'unet3plus': 'путь.pth'}; seg_thr: порог из test_summary_v2.csv (выбран по val)."""
        import seg_models as sm
        if filters: sm.FILTERS = tuple(filters)
        if cat_ch: sm.CAT_CH = cat_ch
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")); self.thr = seg_thr; self.seg = []
        for name, p in seg_weights.items():
            m = sm.UNet3D(filters=sm.FILTERS) if name == "unet3d" else sm.UNet3Plus3D(filters=sm.FILTERS, cat_ch=sm.CAT_CH)
            m.load_state_dict(torch.load(p, map_location=self.dev)); self.seg.append(m.to(self.dev).eval())
        self.det, self.det_cfg = None, None
        if det_dir is not None:                                                  # детектор: те же классы UNet3D, но свои фильтры из detector_config.json
            self.det_cfg = json.load(open(Path(det_dir) / "detector_config.json"))
            self.det = sm.UNet3D(filters=tuple(self.det_cfg["filters"])); self.det.load_state_dict(torch.load(Path(det_dir) / "detector_best.pth", map_location=self.dev)); self.det.to(self.dev).eval()
        self.attr, self.attr_cfg = [], None
        if attr_dir is not None:                                                  # признаки узла: attr_fold*.pt + attr_config.json (train_attributes.py)
            from attr_model import AttrNet
            self.attr_cfg = json.load(open(Path(attr_dir) / "attr_config.json"))
            for f in sorted(Path(attr_dir).glob("attr_fold*.pt")):
                m = AttrNet(pretrained=False); m.load_state_dict(torch.load(f, map_location=self.dev)); self.attr.append(m.to(self.dev).eval())
        self.mal, self.T = [], 1.0
        if mal_dir is not None:
            import timm
            for f in sorted(Path(mal_dir).glob("effb0_fold*.pt")):
                m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1); m.load_state_dict(torch.load(f, map_location=self.dev)); self.mal.append(m.to(self.dev).eval())
            cal = Path(mal_dir) / "calibration.pt"
            if cal.exists(): self.T = float(torch.load(cal, map_location="cpu")["T"])

    @torch.no_grad()
    def prob_volume(self, vol, stride=32, bs=8):
        """Скользящее окно 48³ по телу пациента; перекрытия объединяются максимумом (пик важнее среднего для мелких узлов)."""
        body = np.argwhere(vol[::2, ::2, ::2] > 5) * 2
        lo, hi = (body.min(0), body.max(0) + 1) if len(body) else (np.zeros(3, int), np.array(vol.shape))
        sub = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        pad = [(0, max(0, CROP - s)) for s in sub.shape]; sub = np.pad(sub, pad)
        P = np.zeros(sub.shape, np.float32); S = sub.shape
        coords = [(z, y, x) for z in _starts(S[0], CROP, stride) for y in _starts(S[1], CROP, stride) for x in _starts(S[2], CROP, stride)]
        for i in range(0, len(coords), bs):
            ch = coords[i:i + bs]
            xb = torch.from_numpy(np.stack([sub[z:z + CROP, y:y + CROP, x:x + CROP] for z, y, x in ch]).astype(np.float32) / 255.0)[:, None].to(self.dev)
            with torch.autocast(device_type=self.dev.type, enabled=self.dev.type == "cuda"):
                p = torch.stack([torch.sigmoid(m(xb).float()) for m in self.seg]).mean(0)[:, 0].cpu().numpy()
            for (z, y, x), pp in zip(ch, p):
                sl = (slice(z, z + CROP), slice(y, y + CROP), slice(x, x + CROP)); P[sl] = np.maximum(P[sl], pp)
        out = np.zeros(vol.shape, np.float32)
        out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = P[:hi[0] - lo[0], :hi[1] - lo[1], :hi[2] - lo[2]]
        return out

    def candidates(self, P, min_vox=10, top_k=10):
        lab, n = ndi.label(P > self.thr); out = []
        for i in range(1, n + 1):
            m = lab == i; v = int(m.sum())
            if v < min_vox: continue
            out.append(dict(label=i, centre=tuple(float(c) for c in ndi.center_of_mass(m)), voxels=v,
                            diam_mm=float((6 * v / np.pi) ** (1 / 3)), p_seg_max=float(P[m].max()), p_seg_mean=float(P[m].mean())))
        out.sort(key=lambda d: -d["p_seg_max"]); return out[:top_k], lab

    @torch.no_grad()
    def malignancy(self, vol, centre):
        """Вероятность злокачественности по 2.5D-вырезке (центральные срезы 48³ вокруг узла), ансамбль моделей и 4 отражения; калибровка T."""
        if not self.mal: return None
        o = np.rint(np.asarray(centre) - CROP / 2).astype(int); v = np.zeros((CROP,) * 3, np.float32)
        lo = np.maximum(o, 0); hi = np.minimum(o + CROP, vol.shape)
        if (hi > lo).all(): v[tuple(slice(l - oo, h - oo) for l, h, oo in zip(lo, hi, o))] = vol[tuple(slice(l, h) for l, h in zip(lo, hi))] / 255.0
        c = CROP // 2; t = torch.from_numpy(np.stack([v[c], v[:, c], v[:, :, c]]))[None]
        x = ((F.interpolate(t, size=(128, 128), mode="bilinear", align_corners=False) - MEAN) / STD).to(self.dev); lg = []
        for m in self.mal:
            acc = 0
            for fl in ((), (3,), (2,), (2, 3)): acc = acc + m(torch.flip(x, fl) if fl else x).float()[0, 0]
            lg.append(float(acc / 4))
        return float(1 / (1 + np.exp(-np.mean(lg) / self.T)))

    @torch.no_grad()
    def attributes(self, vol, centre):
        """Признаки узла по той же 2.5D-вырезке: тип (3 класса) и кальцинаты/спикулы/дольчатость с порогами из attr_config.json."""
        if not self.attr: return None
        from attr_model import crop_to_input, TEXTURE_NAMES, BINARY, BINARY_RU
        o = np.rint(np.asarray(centre) - CROP / 2).astype(int); v = np.zeros((CROP,) * 3, np.uint8)
        lo = np.maximum(o, 0); hi = np.minimum(o + CROP, vol.shape)
        if (hi > lo).all(): v[tuple(slice(l - oo, h - oo) for l, h, oo in zip(lo, hi, o))] = vol[tuple(slice(l, h) for l, h in zip(lo, hi))]
        x = crop_to_input(v).to(self.dev); pt = pb = 0
        for m in self.attr:
            for fl in ((), (3,), (2,), (2, 3)):
                lt, lb = m(torch.flip(x, fl) if fl else x); pt = pt + F.softmax(lt.float(), 1)[0].cpu().numpy(); pb = pb + torch.sigmoid(lb.float())[0].cpu().numpy()
        n = 4 * len(self.attr); pt, pb = pt / n, pb / n; thr = self.attr_cfg["thresholds"]
        flags = {k: bool(pb[i] >= thr[k]) for i, k in enumerate(BINARY)}
        return dict(texture=TEXTURE_NAMES[int(pt.argmax())], texture_p=[float(t) for t in pt], **flags, probs={k: float(pb[i]) for i, k in enumerate(BINARY)},
                    text=", ".join([TEXTURE_NAMES[int(pt.argmax())]] + [BINARY_RU[k] + (" есть" if flags[k] else " нет") for k in BINARY]))

    @torch.no_grad()
    def detect(self, vol, top_k=10):
        """Этап 1: том 1 мм → down2 → скользящее окно детектора (среднее по перекрытиям) → кандидаты (центр в вокселах 1 мм, оценка)."""
        cfg = self.det_cfg; P_, ST = cfg["patch"], cfg["stride"]; v2 = down2(vol)
        sub = np.pad(v2, [(0, max(0, P_ - s)) for s in v2.shape]); S = sub.shape; P = np.zeros(S, np.float32); N = np.zeros(S, np.float32)
        coords = [(z, y, x) for z in _starts(S[0], P_, ST) for y in _starts(S[1], P_, ST) for x in _starts(S[2], P_, ST)]
        for i in range(0, len(coords), 4):
            ch = coords[i:i + 4]; xb = torch.from_numpy(np.stack([sub[z:z + P_, y:y + P_, x:x + P_] for z, y, x in ch]).astype(np.float32) / 255.0)[:, None].to(self.dev)
            with torch.autocast(device_type=self.dev.type, enabled=self.dev.type == "cuda"): p = torch.sigmoid(self.det(xb).float())[:, 0].cpu().numpy()
            for (z, y, x), pp in zip(ch, p):
                sl = (slice(z, z + P_), slice(y, y + P_), slice(x, x + P_)); P[sl] += pp; N[sl] += 1
        P = (P / np.maximum(N, 1))[:v2.shape[0], :v2.shape[1], :v2.shape[2]]
        pk = (P == ndi.maximum_filter(P, size=5)) & (P > cfg["thr"])                     # локальные максимумы (как в stage1_detector.ipynb), а не компоненты порога
        lab, n = ndi.label(pk, structure=np.ones((3, 3, 3))); out = []
        for i in range(1, n + 1):
            m = lab == i; c2 = ndi.center_of_mass(m); out.append(dict(centre=tuple(2 * float(v) + 0.5 for v in c2), det_score=float(P[m].max())))   # индекс 2 мм → индекс 1 мм
        out.sort(key=lambda d: -d["det_score"]); return out[:top_k]

    @torch.no_grad()
    def segment_crop(self, vol, centre):
        """Этап 2: вырезка 48³ вокруг кандидата → вероятность узла (ансамбль моделей × 4 отражения) → порог → компонента у центра."""
        o = np.rint(np.asarray(centre) - CROP / 2).astype(int); cr = np.zeros((CROP,) * 3, np.uint8)
        lo = np.maximum(o, 0); hi = np.minimum(o + CROP, vol.shape)
        if (hi > lo).all(): cr[tuple(slice(l - oo, h - oo) for l, h, oo in zip(lo, hi, o))] = vol[tuple(slice(l, h) for l, h in zip(lo, hi))]
        x = torch.from_numpy(cr.astype(np.float32) / 255.0)[None, None].to(self.dev); acc, k = 0, 0
        for m in self.seg:
            for fl in ((), (2,), (3,), (4,)):
                xf = torch.flip(x, fl) if fl else x
                with torch.autocast(device_type=self.dev.type, enabled=self.dev.type == "cuda"): p = torch.sigmoid(m(xf).float())
                acc = acc + (torch.flip(p, fl) if fl else p); k += 1
        P = (acc / k)[0, 0].cpu().numpy(); comp = pick_component(P > self.thr, (CROP // 2,) * 3)
        return o, P, comp

    def run(self, vol, top_k=10, stride=32):
        """Возвращает dict: candidates (список узлов с оценками), labels (uint8-том меток 1..K, 0 — фон), prob (только в старом режиме без детектора)."""
        if self.det is None:                                                      # старый режим: скользящее окно сегментации
            P = self.prob_volume(vol, stride=stride); cands, lab = self.candidates(P, top_k=top_k)
            for c in cands: c["p_malignant"] = self.malignancy(vol, c["centre"]); c["attributes"] = self.attributes(vol, c["centre"])
            return dict(prob=P, labels=lab, candidates=cands)
        labels = np.zeros(vol.shape, np.uint8); out = []; kept = []                 # kept: (центр, радиус) уже принятых очагов — для удаления дублей
        def dup(cen, rad):
            return any(np.linalg.norm(np.asarray(cen) - np.asarray(c0)) < max(8.0, rad + r0 + 3.0) for c0, r0 in kept)
        for c in self.detect(vol, top_k=top_k):
            if dup(c["centre"], 3.0): continue                                      # второй пик внутри уже найденного очага
            o, P, comp = self.segment_crop(vol, c["centre"]); rec = dict(centre=c["centre"], det_score=c["det_score"], seg_p_max=float(P.max()), segmented=comp is not None)
            if comp is not None:
                idx = np.argwhere(comp); v = int(comp.sum()); cen = tuple(float(t) for t in (idx.mean(0) + o)); diam = float((6 * v / np.pi) ** (1 / 3))
                if dup(cen, diam / 2): continue                                    # сегментация сошлась на уже найденном очаге
                rec.update(centre=cen, voxels=v, diam_mm=diam, p_malignant=self.malignancy(vol, cen), attributes=self.attributes(vol, cen)); kept.append((cen, diam / 2))
                k = len(kept); sl_src = tuple(slice(max(0, -int(oo)), CROP - max(0, int(oo) + CROP - s)) for oo, s in zip(o, vol.shape)); sl_dst = tuple(slice(max(0, int(oo)), min(int(oo) + CROP, s)) for oo, s in zip(o, vol.shape))
                sub = labels[sl_dst]; m = comp[sl_src] & (sub == 0); sub[m] = k; rec["label"] = k      # не затираем чужие метки
            else: rec.update(voxels=0, diam_mm=None, p_malignant=None, attributes=None)
            out.append(rec)
        return dict(labels=labels, candidates=out)


if __name__ == "__main__":
    import sys, pandas as pd
    # python lungct_pipeline.py <папка DICOM или файл .nii.gz> unet3d_best.pth unet3plus_best.pth <порог сегментации> <папка malig> <папка detector> <папка attr>
    vol = load_u8(sys.argv[1])
    pipe = LungPipeline({"unet3d": sys.argv[2], "unet3plus": sys.argv[3]}, float(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None, det_dir=sys.argv[6] if len(sys.argv) > 6 else None, attr_dir=sys.argv[7] if len(sys.argv) > 7 else None)
    r = pipe.run(vol); print(pd.DataFrame(r["candidates"]).round(3).to_string(index=False))
