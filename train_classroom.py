import argparse
import random
import re
import shutil
import statistics
from pathlib import Path

SRC = Path("dataset_96x96")     # ảnh gốc, mỗi lớp một thư mục
DST = Path("dataset_split")     # ảnh sau khi chia train/val/test
OUT = Path("model_out")

# xếp theo mức đông tăng dần (phần thống kê lỗi lệch mức dựa vào thứ tự này)
CLASSES = ["trong", "vang", "dong", "rat_dong"]

IMG = 96
COLOR = "rgb"
BATCH = 16
EPOCHS = 80
SEED = 42                       # seed khi train
SPLIT_SEED = 42                 # seed chia dữ liệu, để riêng để đổi SEED không làm đổi tập test
COLOR_AUG = False
RATIO_VAL = 0.2
RATIO_TEST = 0.2
MAX_CLASS_WEIGHT = 3.0          # chặn trên để lớp ít ảnh không bị đẩy trọng số quá cao

IMG_EXT = {".jpg", ".jpeg", ".png"}


# lấy số thứ tự frame (cụm số cuối cùng trong tên file)
def frame_no(p: Path) -> int:
    nums = re.findall(r"\d+", p.stem)
    return int(nums[-1]) if nums else 0


def list_images(d: Path):
    return [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXT]


# gom ảnh theo nguồn: ảnh nằm ngay trong thư mục lớp là "main", mỗi thư mục con là một nguồn riêng
def collect_sources(cls_dir: Path):
    sources = []
    loose = list_images(cls_dir)
    if loose:
        sources.append(("main", loose))
    for sub in sorted(d for d in cls_dir.iterdir() if d.is_dir()):
        files = list_images(sub)
        if files:
            sources.append((sub.name, files))
    return sources


# tách thành các đoạn liên tục
def segment(files):
    files = sorted(files, key=lambda p: (frame_no(p), p.name))
    nums = [frame_no(f) for f in files]
    diffs = [b - a for a, b in zip(nums, nums[1:]) if b > a]
    med = statistics.median(diffs) if diffs else 1
    segs = [[files[0]]]
    for f, a, b in zip(files[1:], nums, nums[1:]):
        # số frame không tăng hoặc nhảy xa hơn 3 lần bước thường gặp thì coi là đoạn mới
        if b <= a or b - a > 3 * med:
            segs.append([])
        segs[-1].append(f)
    return segs


# cắt đoạn thành các khối nhỏ, bỏ vài ảnh ở hai đầu khối
# để các khối kề nhau (có thể rơi vào train và test) bớt giống nhau
def make_chunks(seg, chunk, buffer):
    chunks = []
    for i in range(0, len(seg), chunk):
        c = seg[i:i + chunk]
        if buffer and len(c) > 2 * buffer + 1:
            c = c[buffer:-buffer]
        if c:
            chunks.append(c)
    return chunks


# chia train/val/test theo khối thay vì từng ảnh,
# vì các frame liền nhau gần như giống hệt
def split_dataset():
    rng = random.Random(SPLIT_SEED)
    # xóa bản chia cũ
    if DST.exists():
        shutil.rmtree(DST)
    for sp in ("train", "val", "test"):
        for c in CLASSES:
            (DST / sp / c).mkdir(parents=True, exist_ok=True)

    print(f"\n{'lớp':10}{'ảnh':>6}{'khối':>6}{'train':>7}{'val':>6}{'test':>6}   ghi chú")
    for cls in CLASSES:
        cls_dir = SRC / cls
        if not cls_dir.is_dir():
            raise SystemExit(f"Không thấy thư mục lớp: {cls_dir}")
        sources = collect_sources(cls_dir)
        n_img = sum(len(f) for _, f in sources)
        if n_img == 0:
            raise SystemExit(f"Lớp '{cls}' không có ảnh nào.")

        # cỡ khối khoảng 1/10 số ảnh, giới hạn từ 4 đến 15
        chunk = int(min(15, max(4, n_img // 10)))
        buffer = 1 if chunk >= 8 else 0

        chunks = []
        for name, files in sources:
            for seg in segment(files):
                for c in make_chunks(seg, chunk, buffer):
                    chunks.append((name, c))
        rng.shuffle(chunks)
        n = len(chunks)

        notes = []
        if n < 3:
            groups = {"train": chunks, "val": [], "test": []}
            notes.append("QUÁ ÍT KHỐI: không có val/test cho lớp này")
        else:
            # tỉ lệ tính theo số khối nên số ảnh thực tế có thể lệch một chút
            n_test = max(1, round(n * RATIO_TEST))
            n_val = max(1, round(n * RATIO_VAL))
            groups = {"test": chunks[:n_test],
                      "val": chunks[n_test:n_test + n_val],
                      "train": chunks[n_test + n_val:]}
        if len(sources) < 2:
            notes.append("chỉ 1 video -> test chưa độc lập thật sự")

        counts = {}
        for sp, grp in groups.items():
            counts[sp] = sum(len(c) for _, c in grp)
            for name, files in grp:
                for f in files:
                    # thêm tên nguồn để không bị trùng tên file
                    shutil.copy(f, DST / sp / cls / f"{name}__{f.name}")
        print(f"{cls:10}{n_img:>6}{n:>6}{counts['train']:>7}{counts['val']:>6}{counts['test']:>6}   "
              f"{'; '.join(notes)}")
    print()


def train():
    import numpy as np
    import tensorflow as tf
    L = tf.keras.layers
    tf.keras.utils.set_random_seed(SEED)

    OUT.mkdir(exist_ok=True)
    ch = 3 if COLOR == "rgb" else 1

    def load(split, shuffle):
        return tf.keras.utils.image_dataset_from_directory(
            DST / split, class_names=CLASSES, label_mode="int",
            image_size=(IMG, IMG), color_mode=COLOR, batch_size=BATCH,
            shuffle=shuffle, seed=SEED)

    train_raw, val_ds, test_ds = load("train", True), load("val", False), load("test", False)

    # augment cơ bản, chỉ áp dụng cho tập train
    aug = tf.keras.Sequential([
        L.RandomFlip("horizontal"),
        L.RandomBrightness(0.25, value_range=(0, 255)),
        L.RandomContrast(0.25),
        L.RandomTranslation(0.06, 0.06),
        L.RandomZoom(0.08),
    ])

    # augment màu mạnh hơn (bật bằng --color-aug)
    def color_aug(img, y):
        x = img / 255.0
        if ch == 3:
            x = tf.clip_by_value(x * tf.random.uniform([3], 0.8, 1.2), 0.0, 1.0)  # lệch cân bằng trắng
            x = tf.image.random_hue(x, 0.05)
            x = tf.image.random_saturation(x, 0.6, 1.4)
        x = tf.image.random_brightness(x, 0.25)
        x = tf.image.random_contrast(x, 0.7, 1.3)
        x = tf.pow(tf.clip_by_value(x, 0.0, 1.0), tf.random.uniform([], 0.7, 1.4))  # gamma
        if ch == 3:
            # 20% chuyển sang xám để mô hình bớt phụ thuộc vào màu
            x = tf.cond(tf.random.uniform([]) < 0.2,
                        lambda: tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(x)),
                        lambda: x)
        return tf.clip_by_value(x, 0.0, 1.0) * 255.0, y

    if COLOR_AUG:
        # unbatch để mỗi ảnh được random riêng
        base = train_raw.unbatch().map(color_aug, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH)
    else:
        base = train_raw
    print(f"Cấu hình: màu={COLOR}, color_aug={COLOR_AUG}, seed={SEED}, thư mục ra={OUT}")
    train_ds = base.map(lambda x, y: (aug(x, training=True), y)).prefetch(tf.data.AUTOTUNE)

    # trọng số lớp để bù chênh lệch số ảnh
    counts = [len(list((DST / "train" / c).glob("*"))) for c in CLASSES]
    print("Số ảnh train mỗi lớp:", dict(zip(CLASSES, counts)))
    total = sum(counts)
    class_w = {i: min(MAX_CLASS_WEIGHT, total / (len(CLASSES) * max(n, 1)))
               for i, n in enumerate(counts)}
    print("Trọng số lớp:", {CLASSES[i]: round(w, 2) for i, w in class_w.items()})

    # CNN nhỏ 4 khối conv để chạy được trên ESP32
    inp = tf.keras.Input((IMG, IMG, ch))
    x = L.Rescaling(1 / 127.5, offset=-1)(inp)      # đưa pixel về [-1, 1]
    for f in (8, 16, 24, 32):
        x = L.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU(6.0)(x)
        x = L.MaxPooling2D()(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.3)(x)
    out = L.Dense(len(CLASSES), activation="softmax")(x)
    model = tf.keras.Model(inp, out)
    model.summary()

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, class_weight=class_w,
              callbacks=[
                  tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12,
                                                   restore_best_weights=True),
                  tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                       patience=5, min_lr=1e-5),
              ])
    model.save(OUT / "classroom_model.keras")

    # đánh giá mô hình float trên tập test
    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
    report("FLOAT", y_true, y_pred)

    # khoảng 200 ảnh train để converter ước lượng dải giá trị khi lượng tử hóa
    def rep_data():
        n = 0
        for imgs, _ in train_raw:
            for i in range(len(imgs)):
                yield [tf.expand_dims(imgs[i], 0)]
                n += 1
                if n >= 200:
                    return

    # lượng tử hóa toàn bộ sang int8, kể cả input và output
    def convert(conv):
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = rep_data
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
        return conv.convert()

    try:
        tflite = convert(tf.lite.TFLiteConverter.from_keras_model(model))
    except Exception as e:
        print("from_keras_model lỗi, thử qua SavedModel:", e)
        model.export(str(OUT / "saved_model"))
        tflite = convert(tf.lite.TFLiteConverter.from_saved_model(str(OUT / "saved_model")))

    (OUT / "classroom_model.tflite").write_bytes(tflite)
    print(f"\nKích thước .tflite: {len(tflite)} byte ({len(tflite) / 1024:.1f} KB)")

    # chạy lại test bằng bản int8 để xem lượng tử hóa làm giảm bao nhiêu
    it = tf.lite.Interpreter(model_content=tflite)
    it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    scale, zp = i_d["quantization"]
    print(f"Input int8: scale={scale}, zero_point={zp}  "
          f"(trên board: q = clamp(round(pixel/scale + zero_point), -128, 127))")
    preds = []
    for img, _ in test_ds.unbatch():
        q = np.clip(np.round(img.numpy() / scale + zp), -128, 127).astype(np.int8)[None]
        it.set_tensor(i_d["index"], q)
        it.invoke()
        preds.append(int(np.argmax(it.get_tensor(o_d["index"])[0])))
    report("INT8 (bản sẽ nạp lên ESP32)", y_true, np.array(preds))

    # xuất mô hình thành mảng C để nhúng vào firmware
    rows = [", ".join(f"0x{b:02x}" for b in tflite[i:i + 16]) for i in range(0, len(tflite), 16)]
    (OUT / "classroom_model.cc").write_text(
        "alignas(16) const unsigned char classroom_model[] = {\n  " + ",\n  ".join(rows) +
        f"\n}};\nconst unsigned int classroom_model_len = {len(tflite)};\n")
    (OUT / "labels.txt").write_text("\n".join(f"{i}: {c}" for i, c in enumerate(CLASSES)))
    print(f"\nĐã ghi vào {OUT}/: classroom_model.tflite, classroom_model.cc, labels.txt")


# in accuracy, ma trận nhầm lẫn và recall từng lớp
def report(title, y_true, y_pred):
    import numpy as np
    k = len(CLASSES)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    n = len(y_true)
    acc = (y_true == y_pred).mean() if n else float("nan")
    print(f"\n===== {title}: {n} ảnh test, accuracy = {acc:.3f} =====")
    print("Ma trận nhầm lẫn (hàng = thật, cột = đoán):")
    print(f"{'':10}" + "".join(f"{c:>10}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"{c:10}" + "".join(f"{v:>10}" for v in cm[i]))
    for i, c in enumerate(CLASSES):
        tot = cm[i].sum()
        print(f"  recall {c:9}: " + (f"{cm[i][i] / tot:.2f} ({tot} ảnh)" if tot else "không có ảnh test"))
    wrong = int((y_true != y_pred).sum())
    if wrong:
        # đoán nhầm sang mức kề bên đỡ nghiêm trọng hơn lệch xa
        adj = int((np.abs(y_true - y_pred) == 1).sum())
        print(f"  Trong {wrong} ảnh sai, {adj} ảnh chỉ lệch 1 mức, {wrong - adj} ảnh lệch từ 2 mức trở lên")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-split", action="store_true", help="dùng lại dataset_split đã có")
    ap.add_argument("--split-only", action="store_true", help="chỉ chia dữ liệu rồi dừng")
    ap.add_argument("--color-aug", action="store_true", help="augment màu/độ sáng mạnh khi train")
    ap.add_argument("--gray", action="store_true", help="train bằng ảnh xám 1 kênh (bỏ hẳn thông tin màu)")
    ap.add_argument("--out", default=None, help="thư mục lưu mô hình (mặc định model_out)")
    ap.add_argument("--seed", type=int, default=None, help="seed khi train")
    args = ap.parse_args()
    # ghi đè cấu hình mặc định theo tham số dòng lệnh
    COLOR_AUG = args.color_aug
    if args.gray:
        COLOR = "grayscale"
    if args.out:
        OUT = Path(args.out)
    if args.seed is not None:
        SEED = args.seed
    if not args.skip_split:
        split_dataset()
    if not args.split_only:
        train()