import os, re, sys, glob, json, random
import cv2
import numpy as np
import torch
import torch.nn as nn
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mwa_test as mwa

# --- 1. GOOGLE DRIVE SYNC FOR MWA FOLDER ---
def get_drive_service():
    scope = "".join(["https", "://", "www.", "googleapis", ".com/auth/drive"])
    token_uri = "".join(["https", "://", "oauth2.", "googleapis", ".com/token"])
    creds = Credentials(
        token=None,
        refresh_token=os.environ["GDRIVE_REFRESH_TOKEN"],
        token_uri=token_uri,
        client_id=os.environ["GDRIVE_CLIENT_ID"],
        client_secret=os.environ["GDRIVE_CLIENT_SECRET"],
        scopes=[scope],
    )
    return build("drive", "v3", credentials=creds)

def pull_mwa_folder(service, folder_id, local_dir):
    if not folder_id:
        return
    os.makedirs(local_dir, exist_ok=True)
    res = service.files().list(q=f"'{folder_id}' in parents and trashed=false", fields="files(id, name)").execute()
    for f in res.get("files", []):
        lp = os.path.join(local_dir, f["name"])
        if not os.path.exists(lp):
            req = service.files().get_media(fileId=f["id"])
            with open(lp, "wb") as fh:
                dl = MediaIoBaseDownload(fh, req)
                done = False
                while not done:
                    _, done = dl.next_chunk()
            print(f"[MWA Drive] Downloaded {f['name']}")

def push_mwa_predictions(service, local_dir, folder_id):
    if not folder_id:
        return
    existing = service.files().list(q=f"'{folder_id}' in parents and trashed=false", fields="files(name)").execute().get("files", [])
    existing_names = {f["name"] for f in existing}
    for fp in glob.glob(os.path.join(local_dir, "*.*")):
        fn = os.path.basename(fp)
        if fn not in existing_names:
            media = MediaFileUpload(fp, resumable=True)
            service.files().create(body={"name": fn, "parents": [folder_id]}, media_body=media).execute()
            print(f"[MWA Drive] Uploaded {fn}")

# --- 2. DEDICATED 2D U-NET FOR MWA TUMOUR SEGMENTATION ---
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.net(x)

class MWATumourUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1, self.d2, self.d3 = DoubleConv(1, 32), DoubleConv(32, 64), DoubleConv(64, 128)
        self.bot = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.up3, self.u3 = nn.ConvTranspose2d(256, 128, 2, 2), DoubleConv(256, 128)
        self.up2, self.u2 = nn.ConvTranspose2d(128, 64, 2, 2), DoubleConv(128, 64)
        self.up1, self.u1 = nn.ConvTranspose2d(64, 32, 2, 2), DoubleConv(64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        c1 = self.d1(x)
        c2 = self.d2(self.pool(c1))
        c3 = self.d3(self.pool(c2))
        b = self.bot(self.pool(c3))
        x = self.u3(torch.cat([self.up3(b), c3], 1))
        x = self.u2(torch.cat([self.up2(x), c2], 1))
        x = self.u1(torch.cat([self.up1(x), c1], 1))
        return torch.sigmoid(self.out(x))

def trim_borders(gray):
    nw = np.where(gray < 245)
    if len(nw[0]) == 0:
        return gray
    return gray[nw[0].min():nw[0].max()+1, nw[1].min():nw[1].max()+1]

def train_mwa_unet(img_dir, mask_dir, weights_path):
    exts = (".png", ".jpg", ".jpeg")
    imgs = sorted([f for f in glob.glob(f"{img_dir}/*") if f.lower().endswith(exts)])
    masks = sorted([f for f in glob.glob(f"{mask_dir}/*") if f.lower().endswith(exts)])
    if not imgs or len(imgs) != len(masks):
        return
    print(f"[MWA Train] Training dedicated MWA Tumour U-Net on {len(imgs)} grayscale slices...")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    pairs = []
    for ip, mp in zip(imgs, masks):
        g = clahe.apply(cv2.resize(trim_borders(cv2.imread(ip, 0)), (128, 128))).astype(np.float32) / 255.0
        m = cv2.resize(cv2.imread(mp, 0), (128, 128), interpolation=cv2.INTER_NEAREST)
        m = (m < 127).astype(np.float32) if np.mean(m > 127) > 0.5 else (m > 127).astype(np.float32)
        pairs.append((g, m))

    model = MWATumourUNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    bce = nn.BCELoss()
    model.train()
    for _ in range(50):
        for g, m in pairs:
            if random.random() > 0.5:
                g, m = np.fliplr(g).copy(), np.fliplr(m).copy()
            x = torch.tensor(g).unsqueeze(0).unsqueeze(0)
            y = torch.tensor(m).unsqueeze(0).unsqueeze(0)
            opt.zero_grad()
            p = model(x)
            dice = 1.0 - (2.0 * (p * y).sum() + 1e-5) / (p.sum() + y.sum() + 1e-5)
            loss = 0.5 * (bce(p, y) + dice)
            loss.backward()
            opt.step()
    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
    torch.save(model.state_dict(), weights_path)

def build_patient_from_grayscale(img_path, cfg, weights_path):
    fname = os.path.basename(img_path)
    m_dx = re.search(r"DX(\d+(?:\.\d+)?)MM", fname.upper())
    mwa.DX_MM = float(m_dx.group(1)) if m_dx else 1.0
    mwa.DX = mwa.DX_MM * 1e-3
    mwa.DA = mwa.DX * mwa.DX
    mwa.xs = (np.arange(mwa.N) - (mwa.N - 1) / 2) * mwa.DX_MM
    mwa.X, mwa.Y = np.meshgrid(mwa.xs, mwa.xs)

    gray = trim_borders(cv2.imread(img_path, cv2.IMREAD_GRAYSCALE))
    g64 = cv2.resize(gray, (mwa.N, mwa.N), interpolation=cv2.INTER_AREA)
    yy, xx = np.ogrid[:mwa.N, :mwa.N]
    r_c = np.sqrt((xx - mwa.N / 2) ** 2 + (yy - mwa.N / 2) ** 2)
    fov = r_c <= (0.42 * mwa.N)
    roi = r_c <= (0.28 * mwa.N)

    vessel_mask = cv2.morphologyEx(((g64 > 215) & fov).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0

    tumour_mask = None
    if os.path.exists(weights_path):
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        g128 = clahe.apply(cv2.resize(gray, (128, 128))).astype(np.float32) / 255.0
        model = MWATumourUNet()
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(g128).unsqueeze(0).unsqueeze(0)).squeeze().numpy()
        p64 = cv2.resize((pred > 0.5).astype(np.uint8), (mwa.N, mwa.N), interpolation=cv2.INTER_NEAREST) > 0
        if p64.sum() >= 6:
            tumour_mask = p64 & ~vessel_mask

    if tumour_mask is None or tumour_mask.sum() < 6:
        enh = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(g64)
        st = enh[roi & ~vessel_mask & (enh > 25)]
        thr = np.percentile(st, 25) if st.size > 0 else 80
        cand = cv2.morphologyEx(((enh <= thr) & (enh > 20) & roi & ~vessel_mask).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        nl, lbls, stats, cents = cv2.connectedComponentsWithStats(cand)
        if nl > 1:
            best_l = max(range(1, nl), key=lambda l: stats[l, cv2.CC_STAT_AREA] - 2.0 * np.hypot(cents[l][0]-32, cents[l][1]-32) if stats[l, cv2.CC_STAT_AREA] >= 5 else -1e9)
            tumour_mask = (lbls == best_l)
        else:
            tumour_mask = (r_c <= 8.0)

    labels = np.zeros((mwa.N, mwa.N), dtype=int)
    labels[tumour_mask] = 1
    labels[vessel_mask] = 2
    labels = np.flipud(labels)

    rg = mwa.Regions(labels, cfg.margin_mm, cfg.band_mm)
    vw = mwa.vessel_perfusion_from_flow(4.0) if vessel_mask.any() else 0.0
    pt = mwa.Patient(1, labels, rg, mwa.Props(labels, None, vw), mwa.Props(labels, None, vw), 1.0, 0.0, np.zeros(2), err_vec2=np.zeros(2))
    r1, morph = mwa.plan_probe(pt, cfg)
    r2 = mwa.plan_two_probes(pt, cfg)[0] if int(os.environ.get("MWA_NEEDLES", "1")) == 2 else None
    return pt, r1, r2, g64

def main():
    os.makedirs("data_mwa/inbox", exist_ok=True)
    os.makedirs("predictions_mwa", exist_ok=True)
    weights_path = "models_mwa/mwa_unet.pth"

    service = get_drive_service()
    pull_mwa_folder(service, os.environ.get("GDRIVE_MWA_TRAIN_IMG_ID", ""), "data_mwa/train/images")
    pull_mwa_folder(service, os.environ.get("GDRIVE_MWA_TRAIN_MASK_ID", ""), "data_mwa/train/masks")
    pull_mwa_folder(service, os.environ.get("GDRIVE_MWA_INBOX_ID", ""), "data_mwa/inbox")

    train_mwa_unet("data_mwa/train/images", "data_mwa/train/masks", weights_path)

    needles = int(os.environ.get("MWA_NEEDLES", "1"))
    arms = mwa.parse_arms(os.environ.get("MWA_ARMS", "fixed,settings,suggested_repositioning"), needles)
    cfg = mwa.Config(
        organ=os.environ.get("MWA_ORGAN", "kidney"),
        gauge=int(os.environ.get("MWA_GAUGE", "15")),
        power_w=float(os.environ.get("MWA_POWER", "30")),
        t_end_s=float(os.environ.get("MWA_TIME", "90")),
        n1_placement="planned"
    )
    mwa.init_norm(cfg)

    exts = (".png", ".jpg", ".jpeg")
    inbox = sorted([f for f in glob.glob("data_mwa/inbox/*") if f.lower().endswith(exts) and not os.path.basename(f).startswith("done_")])

    for fp in inbox:
        fn = os.path.basename(fp)
        stem = os.path.splitext(fn)[0]
        tmp_dir = f"predictions_mwa/tmp_{stem}"
        print(f"[MWA Sim] Running closed-loop MWA simulation on {fn}...")

        pt, r1, r2, g64 = build_patient_from_grayscale(fp, cfg, weights_path)
        results = {a: mwa.run_named_arm(pt, cfg, a, needles, record=True) for a in arms}
        mwa.make_plots(pt, r1, results, tmp_dir, ranking2=r2, show_bary=True, stage_s=cfg.stage_s)

        vis = cv2.resize(cv2.cvtColor(g64, cv2.COLOR_GRAY2BGR), (256, 256), interpolation=cv2.INTER_NEAREST)
        lbl_up = cv2.resize(np.flipud(pt.labels).astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
        c_t, _ = cv2.findContours((lbl_up == 1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c_v, _ = cv2.findContours((lbl_up == 2).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, c_t, -1, (0, 0, 255), 2)
        cv2.drawContours(vis, c_v, -1, (255, 0, 0), 2)
        cv2.imwrite(f"predictions_mwa/{stem}_anatomy.png", vis)

        summary = {nm: {k: float(v) if isinstance(v, (int, float, np.floating)) else v for k, v in res["metrics"].items()} for nm, res in results.items()}
        with open(f"predictions_mwa/{stem}_metrics.json", "w") as f:
            json.dump(summary, f, indent=2)

        for pf in glob.glob(f"{tmp_dir}/*.png"):
            os.replace(pf, f"predictions_mwa/{stem}_{os.path.basename(pf)}")
        os.rmdir(tmp_dir)
        os.rename(fp, os.path.join("data_mwa/inbox", f"done_{fn}"))

    push_mwa_predictions(service, "predictions_mwa", os.environ.get("GDRIVE_MWA_PRED_ID", ""))

if __name__ == "__main__":
    main()

