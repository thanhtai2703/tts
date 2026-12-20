# Ứng dụng web: TTS tiếng Việt nhiều giọng

Giao diện web của đề tài: mục tiêu 5, mục 1.3 của `docs/BAO_CAO_KHOA_LUAN.md` và mục 7 của `docs/KE_HOACH_KHOA_LUAN.md`.
Người dùng làm được những việc sau:

- nhập văn bản;
- chọn phong cách rồi chọn giọng, hoặc đọc bằng giọng mới từ audio mẫu;
- đánh dấu chỗ ngắt, đoạn đọc nhanh hay chậm và từ cần nhấn;
- nghe và tải kết quả.

Thư mục này chỉ có phần giao diện, viết bằng TypeScript, React và Vite. Phần chạy mô hình là backend Python (FastAPI), chưa
viết. Backend sẽ bọc lại đường sinh của `_demo_moi/tools_vi/app.py`. Khi chưa có backend, giao diện chạy với **backend giả
lập** ngay trong trình duyệt, giống `app.py --fake`: âm thanh chỉ là tiếng bíp, giọng lấy theo `speakers_demo_ct.tsv`.

## Chạy

Cần Node.js 20.19+ hoặc 22.12+ (kiểm bằng `node -v`). Mọi lệnh chạy trong thư mục `web/`.

| Việc | Lệnh |
|---|---|
| Cài thư viện (lần đầu, khoảng 1 phút) | `npm install` |
| Chạy giao diện với backend giả lập | `npm run dev`, rồi mở http://localhost:5173 |
| Chạy giao diện với backend thật | `npm run dev:api` (backend ở http://127.0.0.1:8000; đổi bằng biến `BACKEND_URL`) |
| Kiểm kiểu TypeScript | `npm run typecheck` |
| Kiểm thử (thẻ nhịp, mã hóa WAV) | `npm test` |
| Kiểm lỗi code | `npm run lint` |
| Đóng gói | `npm run build`, kết quả ở `dist/` |

`dist/` là các file tĩnh. Backend phục vụ luôn các file này (`StaticFiles` của FastAPI), nên máy demo chỉ chạy một tiến trình
Python: không cần Node, không cần mạng.

## Cấu trúc

```
web/
├── index.html, vite.config.ts      trang gốc; cấu hình Vite (chuyển tiếp /api tới backend)
├── package.json, tsconfig*.json    thư viện, lệnh npm; cấu hình TypeScript
├── .env.api                        VITE_API_MODE=http, dùng cho `npm run dev:api`
├── public/favicon.svg
└── src/
    ├── main.tsx, App.tsx           điểm vào; khung trang (đầu trang, hai tab, chân trang)
    ├── index.css                   toàn bộ CSS, màu đặt bằng biến (tự đổi nền tối theo hệ thống)
    ├── config.ts                   chế độ API, giới hạn thanh trượt, audio mẫu, giá trị mặc định dự phòng
    ├── examples.ts                 câu ví dụ (lấy từ app.py)
    ├── api/
    │   ├── types.ts                kiểu dữ liệu: hợp đồng với backend
    │   ├── http.ts                 gọi backend thật, đổi snake_case ↔ camelCase
    │   ├── mock.ts                 backend giả lập
    │   └── index.ts                chọn giả lập hay thật theo VITE_API_MODE
    ├── lib/
    │   ├── tags.ts (+ .test.ts)    thẻ nhịp: chèn thẻ, kiểm thẻ theo đúng luật của vi_frontend.py
    │   ├── wav.ts (+ .test.ts)     mã hóa WAV 16-bit mono
    │   ├── audio.ts                giải mã file, đổi về WAV mono 22 050 Hz
    │   ├── voices.ts               lọc giọng theo phong cách, giọng đề xuất
    │   └── format.ts               số kiểu Việt (4,5 s; 1.250)
    ├── hooks/
    │   ├── useBackend.ts           tải thông tin mô hình và danh sách giọng
    │   ├── useSynthesis.ts         gửi yêu cầu đọc, đếm giờ, hủy
    │   ├── useRecorder.ts          thu âm từ micro
    │   └── useReleaseUrls.ts       giải phóng bộ nhớ âm thanh của các bản cũ
    ├── components/
    │   ├── TextEditor.tsx          ô văn bản, nút chèn thẻ, ví dụ, đếm ký tự, báo lỗi thẻ
    │   ├── ModeSwitch.tsx          chọn chế độ: giọng có sẵn / giọng mới từ audio mẫu
    │   ├── VoicePicker.tsx         chọn phong cách rồi chọn giọng, nghe thử
    │   ├── ReferenceAudioInput.tsx tải hoặc thu audio mẫu, kiểm độ dài, ô xác nhận quyền dùng giọng
    │   ├── SettingsPanel.tsx       tốc độ; nâng cao: temperature, số bước ODE, seed
    │   └── ResultPanel.tsx         nghe, tải, thông tin bản vừa đọc; các lần đọc trước
    └── pages/
        ├── SynthesizePage.tsx      tab "Đọc văn bản"
        └── ComparePage.tsx         tab "So sánh": cùng câu, các giọng hoặc các chế độ, chung một seed
```

## Đối chiếu với mục 7 của kế hoạch

| Mức | Tính năng | Trạng thái |
|---|---|---|
| Bắt buộc | Nhập văn bản có số, ngày tháng | Giao diện xong. Backend chuẩn hóa (`vi_frontend.py`); kết quả hiện văn bản đã chuẩn hóa |
| Bắt buộc | Chọn phong cách, đề xuất giọng | Xong: đổi phong cách thì chọn sẵn giọng đề xuất (`recommended`) |
| Bắt buộc | Nghe và tải | Xong (WAV) |
| Bắt buộc | Đọc văn bản dài | Giao diện nhận tới `max_text_chars` ký tự; backend chia đoạn |
| Bắt buộc | `length_scale` đúng cho từng giọng | Phần của backend |
| Bắt buộc | Audio mẫu: tải 3–10 s, tự lấy 3 s có tiếng nói | Giao diện xong: tải file, kéo thả, thu âm, kiểm độ dài. Backend chọn 3 s |
| Nên có | Tách thanh trượt tốc độ và ngắt nghỉ | Chưa: backend cần nhân độ dài riêng cho dấu câu |
| Nên có | Trang khảo sát nghe | Chưa |
| Nên có | Tab so sánh hai chế độ trên cùng câu | Xong: tab So sánh |
| Ấn tượng | Nghe thử nhanh mọi giọng trong nhóm | Giao diện xong: nút "Nghe thử" hiện khi backend gửi `preview_url` |
| Ấn tượng | Gợi ý giọng theo nội dung; tự kiểm lỗi bằng ASR | Chưa |
| Ấn tượng | Cảnh báo từ lạ kèm từ điển phát âm | Không làm: nhóm bỏ phiên âm bằng từ điển viết tay (P2, 25/11/2026) |

Thẻ nhịp 2a (mục 3.7) đã có: nút chèn thẻ quanh phần đang chọn, kiểm thẻ ngay khi gõ, khóa nút Đọc khi thẻ sai.

## Hợp đồng API (cho backend FastAPI)

Quy ước chung:

- Mọi đường dẫn bắt đầu bằng `/api`; JSON dùng `snake_case`.
- Trường không có giá trị thì gửi `null` hoặc bỏ hẳn.
- Lỗi trả mã 4xx/5xx kèm `{"detail": "câu tiếng Việt cho người dùng"}`, tức `HTTPException` của FastAPI. Riêng `ValueError`
  của `doc_van_ban` (lỗi văn bản, lỗi thẻ) trả mã 400 cùng nội dung lỗi.
- Mô hình chạy trên CPU, nên mỗi lúc chỉ sinh một yêu cầu. `app.py` dùng hàng đợi Gradio với `default_concurrency_limit=1`;
  backend dùng một khóa (lock) quanh lời gọi mô hình. Giao diện cũng gửi lần lượt ở tab So sánh.

### `GET /api/info`

```json
{
  "model": "ct_abc_step=019999",
  "device": "cpu",
  "sample_rate": 22050,
  "has_reference_branch": true,
  "max_text_chars": 5000,
  "defaults": { "speed": 1.0, "temperature": 0.3, "steps": 10 },
  "defaults_audio": { "temperature": 1.0 }
}
```

`defaults` là cấu hình web đã chốt cho chọn giọng: T 0,3, 10 bước ODE. `defaults_audio` ghi đè temperature khi ở chế độ
`audio` (zero-shot), chốt 11/12/2026 theo vòng chẩn đoán (KE_HOACH mục 3.8.4), như `SINH_ZERO_SHOT` của `app.py`. Giao diện
chưa đọc trường này: khi làm backend thì đổi temperature mặc định theo chế độ. `has_reference_branch` lấy từ
`model.audio_mau_cfg.bat`.

### `GET /api/voices`

```json
{
  "styles": [{ "id": "Audiobook", "label": "Sách nói", "description": null }],
  "voices": [
    { "id": 0, "name": "anh_khoi", "style_id": "Audiobook", "gender": null, "hours": 2.94,
      "description": null, "recommended": true, "preview_url": null }
  ]
}
```

Các giá trị lấy như sau:

- `id`, `style_id`, `hours`: lấy từ các cột `id`, `phong_cach`, `so_gio` của `speakers_demo_ct.tsv`.
- `gender`: `"nam"`, `"nu"` hoặc `null`. Lấy từ cột `gioi_tinh` khi file đã có cột này.
- `name`: khi đưa lên công khai, giọng lấy từ YouTube dùng tên ẩn danh (mục 7 kế hoạch).
- `preview_url`: file nghe thử ngắn, sinh trước.

Giao diện chỉ hiện các phong cách có ít nhất một giọng.

### `POST /api/reference/analyze`

Gửi dạng multipart: `reference_audio` là file WAV mono 22 050 Hz, giao diện đã đổi sẵn. Backend kiểm audio mẫu ngay khi người
dùng tải lên, chưa cần sinh.

```json
{ "duration_s": 6.2, "start_s": 1.2, "used_s": 3.0, "speech_ratio": 0.93, "warnings": [] }
```

Các trường lấy từ `tt` của `engine.audio_mau(file, lufs=-20)`: `bat_dau_giay`, `so_khung * 256 / 22050`,
`ti_le_tieng_noi`. `warnings` có lời nhắc thu lại khi `tt["ngan"]` hoặc `ti_le_tieng_noi < 0,85`, như
`AM_TIENG_NOI_TOI_THIEU` của `app.py`.

### `POST /api/synthesize`

Gửi dạng multipart:

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `text` | chuỗi | Văn bản thô, có thể có thẻ nhịp |
| `mode` | `id_audio` \| `id` \| `audio` | Cùng giá trị với `--che-do` của `app.py` |
| `voice_id` | số, có thể thiếu | Bắt buộc với `id_audio`, `id`. Với `audio`: không có file thì dùng audio mẫu đã lưu của giọng này, ID vẫn rỗng (dòng "Chỉ audio mẫu" ở tab So sánh) |
| `speed` | số | `length_scale` = `length_scale` của giọng / `speed`; chế độ `audio`: 1 / `speed` |
| `temperature`, `steps` | số | Như thanh trượt của `app.py` |
| `seed` | số, có thể thiếu | Thiếu là ngẫu nhiên; đoạn thứ k dùng `seed + k`, như `doc_van_ban` |
| `reference_audio` | file, có thể thiếu | Audio mẫu tải lên hoặc thu (chế độ `audio`) |

```json
{
  "audio_url": "/api/audio/3f2a9c.wav",
  "duration_s": 12.4,
  "elapsed_s": 2.1,
  "segments": [{ "text": "ngày hai tháng chín năm hai nghìn không trăm hai mươi tư, …", "ipa": "…" }],
  "vocoder": "HiFi-GAN tinh chỉnh (5 giọng dự án)",
  "reference": null,
  "warnings": []
}
```

Cách backend dựng kết quả:

- `segments` là `table` của `doc_van_ban`: danh sách cặp (văn bản đã chuẩn hóa, IPA).
- `reference` có khi chế độ `audio` dùng file tải lên, cùng dạng với `/api/reference/analyze`.
- Các tham số còn lại giữ cấu hình web đã chốt: `cach_do_dai="tb"` (K1), thẻ 2a bật, không đệm câu ngắn.
- Chế độ `audio` (ID rỗng) sinh với CFG w 2, nhánh `mu_tb` (`SINH_ZERO_SHOT` của `app.py`, chốt 11/12/2026). Decoder chạy hai
  lần nên chậm gấp khoảng đôi; trên CPU khoảng 1 giây cho mỗi giây audio. Các chế độ chọn giọng không dùng CFG.
- Giây ngừng của `[ngắt]` không ghi số lấy theo phong cách của giọng, như `NGAT_MAC_DINH`, `NGAT_KHAC` trong `app.py`.

Chọn vocoder theo nguồn giọng, không theo chế độ:

- Giọng đã học (có `voice_id`) dùng HiFi-GAN tinh chỉnh, khử rè 0,00025.
- Audio mẫu tải lên dùng HiFi-GAN universal, khử rè 0,02 (luật 4, mục 3.6).

Nhờ vậy ba dòng ở tab So sánh "các chế độ" chỉ khác nhau ở cách đưa thông tin giọng vào mô hình.

### `GET /api/audio/{tên}.wav`

Trả file WAV đã sinh (`audio/wav`). Giữ file ít nhất vài giờ để nút Tải và mục "Các lần đọc trước" còn dùng được.

## Ghi chú

- **Micro:** trình duyệt chỉ cho thu âm khi trang mở qua `localhost` hoặc `https`. Nếu máy khác trong mạng LAN mở trang qua
  `http://<ip>`, nút Thu âm sẽ báo lỗi; khi đó dùng tải file, hoặc mở trang ngay trên máy chạy backend.
- **Bản thu:** thu âm tắt khử ồn, khử vọng và tự chỉnh mức của trình duyệt để giữ nguyên âm sắc. Backend tự chỉnh độ to về
  −20 LUFS. Mọi audio mẫu đều được đổi sang WAV mono 22 050 Hz ngay trong trình duyệt trước khi gửi.
- **Quyền dùng giọng:** chế độ audio mẫu cần đánh dấu ô xác nhận rằng giọng là của người dùng hoặc của người đã đồng ý, và chỉ
  dùng cho nghiên cứu.
- **Không cần mạng:** không dùng font hay thư viện tải từ mạng.
- **Thẻ nhịp:** giao diện kiểm thẻ theo từng câu, chặt hơn backend một chút: backend gộp câu thành đoạn trước khi kiểm. Backend
  vẫn kiểm lại bằng `tach_the`. Kiểm thử trong `src/lib/tags.test.ts` lặp lại các ca của `SELFTEST_THE` trong
  `vi_frontend.py`.
