# Trao đổi với giảng viên, 12/11/2026: Matcha-TTS lai cho tiếng Việt nhiều giọng

Báo cáo ngắn, tập trung vào bốn câu hỏi: (1) đề tài thay đổi gì so với Matcha-TTS gốc; (2) mô hình nền làm gì, học trên dữ
liệu nào, kết quả ra sao; (3) bản tinh chỉnh `ct_a` là gì và vì sao không chỉ đưa dữ liệu mới vào mô hình nền; (4) so với
v2b (Matcha gốc, chỉ train trên dữ liệu dự án), cách làm mới mang lại gì.

Thuật ngữ: **audio mẫu** là một đoạn audio khoảng 3 giây của giọng cần bắt chước (tiếng Anh: speech prompt), không phải câu
mô tả bằng chữ. **Zero-shot** là đọc bằng giọng của người chưa có trong dữ liệu train, chỉ từ audio mẫu đó.

---

## 1. Thay đổi so với Matcha-TTS gốc

Mã gốc: Matcha-TTS (Mehta và cộng sự, ICASSP 2024), commit `bd4d90d`. Mọi thay đổi nằm trong `matcha_prep/matcha_overlay/`,
chép đè lên bản clone khi dựng cây; bản clone không bị sửa.

### 1.1. Kiến trúc Matcha-TTS gốc

```mermaid
flowchart LR
  T["Âm vị"] --> EMB["Embedding + prenet<br/>3 lớp conv"]
  SPK["ID người nói<br/>embedding 64 chiều"] --> CAT["Ghép ID vào<br/>mọi vị trí"]
  EMB --> CAT
  CAT --> TR["Transformer encoder<br/>6 lớp, 2 đầu, RoPE"]
  TR --> MU["proj_m → μ<br/>80 chiều mỗi âm vị"]
  TR -- "tách gradient" --> DP["Bộ độ dài tất định<br/>2 lớp conv, MSE trên log"]
  MU --> UP["Nhân bản μ theo độ dài<br/>→ μ_y"]
  DP --> UP
  UP --> UN["U-Net ước lượng vận tốc<br/>v(x_t, t; μ_y, ID)"]
  SPK -- "ghép 1 lần ở đầu vào" --> UN
  N["Nhiễu × temperature"] --> ODE["Bộ giải ODE Euler<br/>10 bước"]
  UN -- "vận tốc mỗi bước" --> ODE
  ODE --> MEL["Mel 80 kênh"] --> VOC["HiFi-GAN"] --> WAV["Sóng âm 22 050 Hz"]
  Y["Mel thật (khi train)"] -.-> MAS["MAS: căn âm vị ↔ khung"]
  MU -.-> MAS
  MAS -.-> DP
```

Đường liền là lúc sinh; đường nét đứt chỉ có khi train.

- **Text encoder.** Âm vị đi qua embedding, prenet và 6 lớp transformer. Kết quả là `μ` (mel trung bình) cho từng âm vị. ID
  người nói (64 chiều) được ghép vào trước transformer, nên encoder rộng 256 kênh.
- **Bộ độ dài.** Học trên đầu ra encoder đã tách gradient. Đích là log độ dài do MAS tìm ra khi train; loss là MSE.
- **Decoder.** Flow matching (OT-CFM). Một U-Net 1D (khối resnet và transformer) ước lượng vận tốc. Bộ giải Euler đi 10 bước
  từ nhiễu tới mel. ID chỉ được ghép **một lần** ở đầu vào U-Net, còn bước thời gian `t` đi vào mọi khối resnet.
- **Loss khi train:** loss độ dài (MSE), prior loss (`μ_y` so với mel thật), loss flow matching của decoder.

### 1.2. Kiến trúc của đề tài

Ô cam là phần thêm hoặc sửa; ô trắng giữ nguyên như Matcha gốc.

```mermaid
flowchart LR
  TXT["Văn bản tiếng Việt"] --> FE["Chuẩn hóa số, ngày<br/>IPA espeak-ng 1.52<br/>229 ký hiệu"]
  FE --> P1["Embedding âm vị<br/>+ prenet"]
  AM["Audio mẫu 3 s<br/>259 khung mel"] --> P2["Chiếu mel 80 → 192<br/>+ prenet dùng chung"]
  P1 --> SEG["+ embedding đoạn<br/>âm vị / audio mẫu"]
  P2 --> SEG
  ID["ID người nói<br/>1024 hàng, 1023 = ID rỗng"] --> CAT["Chuỗi [audio mẫu ; âm vị]<br/>ghép ID 64 chiều"]
  SEG --> CAT
  CAT --> TR["Transformer encoder<br/>6 lớp, RoPE"]
  TR --> SL["Giữ phần âm vị"]
  TR --> HM["Trung bình đầu ra<br/>trên đoạn audio mẫu"]
  SL --> MU["proj_m → μ"]
  SL -- "h, tách gradient" --> DP["C: bộ độ dài flow matching<br/>Euler 10 bước × temperature độ dài"]
  MU --> UP["Nhân bản μ theo độ dài<br/>→ μ_y"]
  DP --> UP
  ID --> GV["A: vector giọng 320 chiều<br/>MLP 320 → 256 → 1024"]
  HM --> GV
  UP --> UN["U-Net ước lượng vận tốc"]
  ID -- "ghép ở đầu vào, như gốc" --> UN
  GV -- "cộng vào time embedding<br/>→ mọi khối resnet" --> UN
  N["Nhiễu × temperature"] --> ODE["B: Euler 10 bước + CFG<br/>v = v_không + w·(v_có − v_không)"]
  UN -- "v_có và v_không" --> ODE
  ODE --> MEL["Mel 80 kênh"] --> VOC["HiFi-GAN"] --> WAV["Sóng âm"]

  classDef moi fill:#FBE6D6,stroke:#B4501E,color:#14213D
  class FE,AM,P2,SEG,CAT,SL,HM,DP,GV,ODE moi
```

| Thành phần | Matcha-TTS gốc | Đề tài | Vì sao |
|---|---|---|---|
| Đầu vào chữ | espeak tiếng Anh, bảng ký hiệu tiếng Anh | Chuẩn hóa tiếng Việt, IPA espeak-ng 1.52, bảng 229 ký hiệu | Tiếng Việt |
| Thông tin giọng | Chỉ ID | **Nhánh audio mẫu (kiểu P-Flow):** 3 s mel đặt trước âm vị trong cùng transformer; vẫn giữ ID | Một mô hình chạy được cả chọn giọng lẫn zero-shot |
| Bộ độ dài | Tất định, MSE trên log | **C:** flow matching một chiều, lấy mẫu log độ dài từng âm vị | Câu sinh ngắn và ít ngừng có hệ thống (mục 2.5) |
| Giọng vào decoder | Ghép 1 lần ở đầu vào U-Net | **A:** thêm vector giọng (ID + audio mẫu) cộng vào time embedding, nên vào mọi khối resnet | Độ giống giọng thấp (mục 2.5, mục 3) |
| Bộ giải ODE | 1 dự đoán mỗi bước | **B:** classifier-free guidance khi sinh, 3 kiểu nhánh không điều kiện | Thêm một núm điều khiển ngoài temperature |
| MAS, prior loss, U-Net, HiFi-GAN, cấu hình mel | — | Giữ nguyên (chỉ thêm mask loss) | — |

**Thay đổi khi train** (không thấy trên sơ đồ):

1. Audio mẫu được cắt ngẫu nhiên 3 s **trong chính câu đang học**, và đoạn đó bị loại khỏi prior loss và loss decoder. Theo
   P-Flow, thiếu bước này thì mô hình chỉ học chép lại audio mẫu.
2. Bỏ ngẫu nhiên, độc lập từng mẫu: ID với xác suất 0,5 (thay bằng ID rỗng 1023), audio mẫu 0,2 (che bằng mask), `μ` của
   decoder 0,1 (thay bằng 0). Kết quả: 40 % mẫu có cả ID lẫn audio mẫu, 40 % chỉ audio mẫu, 10 % chỉ ID, 10 % không có thông
   tin giọng. Nhóm cuối chính là nhánh không điều kiện mà B cần, nên B không phải train thêm.
3. A: lớp cuối của MLP khởi tạo bằng 0, nên mô hình có A lúc bắt đầu cho kết quả y hệt mô hình nền.
4. C: đích vẫn là độ dài do MAS tính, loss là OT-CFM thay cho MSE.

**Nguyên tắc cài đặt.** Mọi thay đổi nằm sau cờ cấu hình, mặc định tắt. Tắt cờ thì kết quả y hệt Matcha gốc từng bit. 9
kiểm thử hồi quy trên CPU (`tools_vi/kiem_thu_lai.py`) đều đạt; ví dụ kiểm thử 9 cho thấy trên dữ liệu tổng hợp, bộ độ dài
flow khôi phục độ dài trung bình trong khoảng 0,9–1,1, còn bộ tất định tốt nhất chỉ đạt 0,835.

Số tham số: mô hình nền 20,9 triệu; thêm A 21,3 triệu; thêm A và C 21,5 triệu (bộ độ dài flow 609 nghìn tham số thay cho
bộ tất định 395 nghìn).

---

## 2. Mô hình nền

### 2.1. Nhiệm vụ và mục đích

Mô hình nền là **một lần huấn luyện trên dữ liệu công khai**, dùng cho hai việc:

- **Học tiếng Việt** (chữ, thanh điệu, nhịp) từ nhiều người. Các giọng dự án chỉ có vài giờ mỗi giọng, không đủ để học từ
  đầu.
- **Làm điểm khởi tạo chung** cho mọi bản tinh chỉnh. Các bản đối chứng, A, A+C đều bắt đầu từ cùng trọng số này, nên so
  sánh giữa chúng là công bằng.

Cùng một bộ trọng số chạy được ba chế độ sinh:

| Chế độ | Đưa vào | Dùng cho |
|---|---|---|
| Chọn giọng | ID + audio mẫu cố định của giọng | Giọng đã học |
| Chỉ ID | ID | Đối chứng khi so các cách đưa giọng vào |
| Audio mẫu (zero-shot) | 3 s audio của người bất kỳ, ID rỗng | Giọng mới, không cần train |

### 2.2. Dữ liệu: PhoAudiobook

Chỉ dùng PhoAudiobook (dữ liệu công khai, dùng cho nghiên cứu); dữ liệu dự án không có trong huấn luyện trước. Dựng bằng
`build_pho_nen.py` trong 24 phút.

| Hạng mục | Số |
|---|---|
| Train | 275 804 mẫu, **879,0 giờ, 710 người** (ID 100–809) |
| Độ dài mẫu | 10–15 s, trung vị 11,3 s |
| Tốc độ đọc | trung vị 3,35 âm tiết/s (10 % chậm nhất dưới 2,69; 10 % nhanh nhất trên 4,02) |
| Chuẩn hóa | 22 050 Hz mono, −20 LUFS mỗi người, IPA |
| Bị loại | 763 827 mẫu ngoài cửa sổ 10–15 s (đây là bản chưa ghép của chính các câu dài, trùng nội dung); 2 296 viết tắt/từ mượn; 681 lặp vòng; 84 ảo giác Whisper; 26 tốc độ bất thường; 1 trùng câu test |

**Phân bố theo người nói: lệch mạnh.**

| Số giờ mỗi người | Số người | Tổng giờ | Tỉ lệ giờ |
|---|---|---|---|
| dưới 15 phút | 189 (27 %) | 20,1 | 2,3 % |
| 15–30 phút | 107 | 40,2 | 4,6 % |
| 0,5–1 giờ | 126 | 93,4 | 10,6 % |
| 1–2 giờ | 118 | 160,9 | 18,3 % |
| 2–4 giờ | 170 (24 %) | 564,4 | 64,2 % |

Trung vị 0,73 giờ mỗi người, trung bình 1,24 giờ; ít nhất 0,02 giờ, nhiều nhất 3,95 giờ. 10 % người nhiều dữ liệu nhất
chiếm 30,7 % số giờ.

**Phân bố độ dài mẫu:** 10–11 s 40,3 %; 11–12 s 33,3 %; 12–13 s 15,9 %; 13–14 s 6,9 %; 14–15 s 3,6 %.

**Chia tập:**

| Tập | Dùng để | Quy mô |
|---|---|---|
| Val chọn giọng | chọn mốc | 200 câu, 200 người đã có trong train (1 câu mỗi người, bỏ khỏi train) |
| val_zs | chọn mốc zero-shot | 141 câu, 5 người chưa gặp (tập validation của PhoAudiobook) |
| PAB-S / PAB-U | test, đo một lần | 262 câu, 20 người đã gặp / 121 câu, 20 người chưa gặp (tác giả bộ dữ liệu đã nghe sửa) |
| train_thu | dữ liệu trộn khi tinh chỉnh | 27 190 mẫu, 86,8 giờ, khoảng 8 phút mỗi người, đủ 710 người |

### 2.3. Huấn luyện

| Hạng mục | Giá trị |
|---|---|
| Phần cứng | 1 × RTX 3090 24 GB (thuê) |
| Thời gian | **30 giờ 39 phút** (8–10/11/2026), tính cả validation |
| Số bước | 200 000 bước, 1,83 bước/s, khoảng 23,2 epoch (8 619 bước mỗi epoch) |
| Tối ưu | Adam, lr 1e-4 cố định, batch 32, fp16 trộn |
| Kích thước | 20,9 triệu tham số (mặc định của Matcha) |
| Lưu và đo | checkpoint mỗi 5 000 bước; đo bằng số ở các mốc 5 000–25 000 rồi mỗi 25 000 bước |

Chọn mốc bằng số đo, không bằng loss: loss val thấp nhất quanh 100 000 bước (1,531) rồi nhích lên (1,550 ở mốc cuối) trong
khi SECS và CER vẫn tốt dần, vì loss flow matching dao động theo nhiễu rút ngẫu nhiên. Từ 150 000 bước, SECS zero-shot chỉ
tăng 0,001 mỗi 25 000 bước (nhỏ hơn sai số ±0,004), nên dừng ở 200 000 và chọn mốc **199 999**.

### 2.4. Kết quả ở mốc 199 999

Cách đo chung: 10 bước ODE, temperature 0,3, HiFi-GAN. CER bằng PhoWhisper-large (như bài PhoAudiobook). SECS tâm: độ giống
giữa câu sinh và tâm giọng dựng từ 10 clip train, đo bằng ECAPA. Nhận dạng giọng: tâm gần nhất trong 710 người có đúng là
người đó không.

**Chọn giọng, 200 câu val của 200 người đã gặp:**

| Điều kiện | CER % | SECS tâm | Nhận dạng giọng % | Độ dài sinh/thật | Ngừng sinh/thật |
|---|---|---|---|---|---|
| Audio thật | 1,2 | 0,876 | 91,0 | — | — |
| Mel thật qua HiFi-GAN | 1,7 | 0,863 | 93,5 | 1,00 | 1,01 |
| Chỉ ID | 1,2 | 0,649 | 35,5 | 0,75 | 0,69 |
| ID + audio mẫu | 1,1 | 0,657 | 40,0 | 0,77 | 0,73 |

**Zero-shot** (SECS-WavLM so với audio mẫu; mỗi câu sinh hai bản cùng seed, với audio mẫu đúng người và của người khác; Hiệu =
hai SECS trừ nhau, theo cặp câu):

| Tập | SECS đúng người (trần) | SECS người khác | Hiệu | CER % (audio thật) |
|---|---|---|---|---|
| val_zs, 5 người chưa gặp | 0,943 (0,953) | 0,754 | 0,188 | 1,1 (0,6) |
| PAB-U, 20 người chưa gặp | 0,903 (0,936) | — | 0,179 | 1,0 (0,5) |
| PAB-S, 20 người đã gặp | 0,932 (0,950) | — | 0,219 | 0,9 (0,5) |

**Qua các mốc** (zero-shot trên val_zs):

| Bước | 5 000 | 25 000 | 50 000 | 100 000 | 150 000 | 200 000 |
|---|---|---|---|---|---|---|
| SECS đúng người | 0,813 | 0,901 | 0,923 | 0,935 | 0,941 | 0,943 |
| Hiệu | 0,106 | 0,138 | 0,154 | 0,173 | 0,181 | 0,188 |
| CER % | 28,5 | 4,0 | 2,9 | 2,0 | 1,7 | 1,1 |

### 2.5. Giải thích kết quả

1. **Chữ và thanh điệu học tốt.** CER 0,9–1,2 % ở mọi chế độ và mọi tập, ngang audio thật. Đây là phần khó nhất và là phần
   được mang sang tinh chỉnh.

2. **Mô hình thật sự dùng audio mẫu.** Hiệu 0,18–0,22, gấp đôi ngưỡng 0,10 đặt trước: đổi audio mẫu sang người khác thì
   giọng sinh ra đổi theo. Lưu ý: thang SECS-WavLM-base cho điểm cao với mọi giọng (hai người khác nhau đã được 0,71–0,78),
   nên chỉ dùng để so tương đối; độ giống giọng tuyệt đối đo bằng ECAPA.

3. **Độ giống giọng ở chế độ chọn giọng chỉ trung bình** (SECS tâm 0,657 so với 0,876; nhận dạng 40 % so với 91 %). Tách theo
   số giờ dữ liệu của từng người trong 200 người val:

   | Số giờ train của người đó | Số người | Nhận dạng %: thật / chỉ ID / ID + audio mẫu | SECS tâm: chỉ ID / ID + audio mẫu |
   |---|---|---|---|
   | dưới 15 phút | 52 | 94 / **4** / 12 | 0,532 / 0,580 |
   | 15 phút–1 giờ | 66 | 95 / 21 / 39 | 0,654 / 0,661 |
   | 1–2 giờ | 27 | 93 / 56 / 52 | 0,692 / 0,690 |
   | từ 2 giờ | 55 | 82 / **73** / 62 | 0,733 / 0,710 |

   - Lượng dữ liệu mỗi người là yếu tố lớn nhất: người dưới 15 phút gần như không được nhận ra, người từ 2 giờ được nhận ra
     62–73 %. Mà 27 % số người trong PhoAudiobook có dưới 15 phút.
   - Audio mẫu giúp nhiều nhất với người ít dữ liệu (nhận dạng 4 → 12 %, 21 → 39 %). Với người nhiều dữ liệu, ID một mình lại
     tốt hơn (73 so với 62 %). Hiện tượng này cũng thấy trên PAB-S (chỉ ID 0,721 so với ID + audio mẫu 0,692): audio mẫu cố
     định ở đây được chọn tự động (câu train đầu tiên), nên có thể kéo giọng về một bản ghi cụ thể. Vì vậy với giọng dự án,
     audio mẫu cố định được chọn bằng tai.
   - Ngay cả người có từ 2 giờ vẫn còn cách audio thật xa (SECS tâm 0,733 so với 0,868). Phần này không do thiếu dữ liệu;
     nguyên nhân có khả năng là kiến trúc: decoder chỉ nhận giọng một lần ở đầu vào (mục 3).
   - Vocoder không phải nguyên nhân: mel thật qua HiFi-GAN vẫn đạt SECS cặp 0,974.

4. **Câu sinh ngắn và ít ngừng, có hệ thống.** Độ dài sinh/thật 0,70–0,77 gần như không đổi từ 5 000 đến 200 000 bước; số
   khoảng ngừng chỉ 0,59–0,73 lần bản thật. Train thêm không sửa được, nên đây là sai lệch của bộ độ dài: học MSE trên log
   thì dự đoán gần trung vị; nếu sai số log có độ lệch chuẩn σ thì độ dài trung bình bị nhân exp(−σ²/2) (σ ≈ 0,76 là đủ ra
   0,75; σ chưa đo trực tiếp). Đây là lý do làm C.

   C đã được train riêng trên mô hình nền đóng băng (50 000 bước, khoảng 4,4 giờ). Kết quả: độ dài 0,75 → 0,96, ngừng 0,69 →
   0,99, đạt ngưỡng; nhưng CER tăng 1,1 → 2,1 % (zero-shot 1,1 → 2,2 %), chưa đạt ngưỡng "CER tăng không quá 0,3 điểm". Bước
   tiếp theo là giảm temperature độ dài (0,7 và 0,5).

5. **Chế độ chỉ ID yếu nhất**, đúng như dự kiến: chỉ 10 % mẫu train ở điều kiện này. Nghe 10 câu ở mốc 134 999: 4 người bị
   sinh giọng trầm hơn thật; hai giọng nữ 178 và 194 Hz thành khoảng 85 Hz, thêm audio mẫu thì về lại 149 và 163 Hz.

**Quyết định:** giữ mô hình nền, không huấn luyện lại. Muốn khá hơn rõ phải thêm người nói hoặc tăng kích thước mạng, tốn
thêm khoảng 30 giờ GPU mà không chắc lợi trước hạn 31/1/2027. Ba sửa đổi A, B, C nhắm vào ba nguyên nhân ở trên.

---

## 3. Bản tinh chỉnh `ct_a`

### 3.1. Nhiệm vụ và mục đích

`ct_a` = **mô hình nền + sửa đổi A, tinh chỉnh trên 5 giọng dự án**. Mục đích: đo xem đưa giọng vào mọi khối decoder có làm
giọng sinh ra giống hơn không, so với chỉ tinh chỉnh mà không sửa gì.

**Chỉ đưa dữ liệu mới vào mô hình nền có đủ không?** Có, và đó chính là bản đối chứng `ct_doi_chung`. Tinh chỉnh mô hình nền
trên dữ liệu 5 giọng dự án sẽ dạy mô hình các ID mới (hàng 0–4 của bảng ID chưa từng được train) và cách đọc của từng giọng.
Đây là cách làm chuẩn, và chắc chắn làm 5 giọng đó tốt lên.

Nhưng đề tài là **cải tiến Matcha-TTS**, nên phải trả lời được: ngoài việc đưa dữ liệu mới vào, sửa kiến trúc có làm tốt hơn
không? Muốn trả lời thì cần các bản giống hệt nhau, chỉ khác đúng một sửa đổi:

| Bản | Thêm gì | Khởi tạo | Trạng thái 12/11 |
|---|---|---|---|
| `ct_doi_chung` | Không gì: chỉ đưa dữ liệu mới vào mô hình nền | Mô hình nền | Chưa train (lần thuê máy sau) |
| `ct_a` | + A: vector giọng vào mọi khối decoder | Mô hình nền | Đã train 10 000 bước, chưa đo |
| `ct_abc` | + A + C | Mô hình nền + C đã train riêng | Đã train 20 000 bước, đã đo; bản demo |

`ct_a` so với `ct_doi_chung` cho tác dụng riêng của A; `ct_abc` so với `ct_a` cho tác dụng của C. B là CFG lúc sinh, đo trên
chính các bản này. Nếu chỉ có `ct_a` mà không có đối chứng, phần tốt lên do được train thêm trên dữ liệu mới sẽ bị tính nhầm
cho A.

**A làm cụ thể gì:**

1. **Vector giọng 320 chiều** = embedding ID (64 chiều; hàng ID rỗng khi không có ID) ghép với trung bình đầu ra encoder trên
   đoạn audio mẫu (256 chiều; bằng 0 khi không có audio mẫu).
2. **MLP nhỏ** 320 → 256 → 1024 (khoảng 0,35 triệu tham số) chiếu vector này lên đúng kích thước của time embedding, rồi cộng
   vào. Nhờ vậy giọng đi vào **mọi khối resnet** của decoder, giống cách bước thời gian `t` đi vào, ở cả ba chế độ.
3. **Lớp cuối của MLP khởi tạo bằng 0.** Lúc bắt đầu tinh chỉnh, `ct_a` cho kết quả y hệt mô hình nền (kiểm thử 8: loss y hệt
   từng bit). Mô hình tự học cách dùng đường mới, nên không có nguy cơ làm hỏng mô hình nền ngay từ đầu.

### 3.2. Dữ liệu: `data/ct`

Dùng chung cho cả ba bản tinh chỉnh. Gồm dữ liệu 5 giọng dự án trộn với một phần PhoAudiobook.

| Phần | Dòng | Giờ | Tỉ lệ giờ |
|---|---|---|---|
| 5 giọng dự án, mỗi câu lặp 2 lần | 11 796 | 36,6 | 29,7 % |
| PhoAudiobook `train_thu`: 710 người, khoảng 8,1 phút mỗi người | 27 190 | 86,8 | 70,3 % |
| Tổng | 38 986 | 123,4 | |

**Phân bố theo giọng dự án** (sau khi lọc; thuyminh tạm bỏ, bổ sung sau):

| Giọng | Phong cách | Câu train | Giờ train | Độ dài câu trung vị | Tốc độ đọc trung vị | Câu val |
|---|---|---|---|---|---|---|
| anh_khoi | Sách nói | 684 | 2,24 | 13,1 s | 3,45 âm tiết/s | 40 |
| hong_nhung | Sách nói | 1 644 | 5,45 | 13,1 s | 3,27 âm tiết/s | 40 |
| manh_tuan | Sách nói | 1 817 | 4,97 | 10,0 s | 3,01 âm tiết/s | 40 |
| news_01 | Tin tức | 940 | 3,00 | 11,9 s | 4,70 âm tiết/s | 40 |
| news_02 | Tin tức | 813 | 2,65 | 12,3 s | 4,78 âm tiết/s | 40 |
| **Tổng** | | **5 898** | **18,31** | | | **200** |

- Cả 5 giọng đều có từ 2 giờ trở lên. Trong mô hình nền, người ở mức dữ liệu này được nhận dạng đúng 62–73 % (mục 2.5).
- Hai giọng tin tức đọc nhanh hơn hẳn: 4,7–4,8 âm tiết/s, so với trung vị 3,35 của PhoAudiobook.
- Lý do lặp câu dự án 2 lần: để giọng dự án chiếm khoảng 30 % số giờ. Lý do trộn PhoAudiobook: (a) để nhánh audio mẫu không
  quên cách bắt chước giọng lạ; (b) để MLP của A học một cách dùng giọng chung cho 710 người, không chỉ khớp riêng 5 giọng.
- Dữ liệu dự án được làm bằng quy trình riêng: tách giọng bằng Demucs, Whisper-large-v3, gán giọng bằng ECAPA, đối chiếu với
  PhoWhisper-large (giữ câu mà hai ASR lệch nhau không quá 10 %), −20 LUFS, IPA.
- Val: 200 câu (40 mỗi giọng), không có trong train. Audio mẫu cố định của từng giọng là một câu train, chọn bằng tai.

### 3.3. Huấn luyện

| Hạng mục | Giá trị |
|---|---|
| Khởi tạo | Mô hình nền `pho_nen_step=199999`; 4 tensor MLP của A là mới, lớp cuối bằng 0 |
| Phần được train | Toàn bộ mạng, 21,3 triệu tham số |
| Số bước | 10 000, khoảng 8,2 epoch của `data/ct` (1 219 bước mỗi epoch): mỗi câu dự án được thấy khoảng 16 lần, mỗi câu PhoAudiobook khoảng 8 lần |
| Tối ưu | Adam, lr 1e-4 cố định, batch 32, seed 1234; giống hệt `ct_abc` và `ct_doi_chung` |
| Thời gian | Khoảng 2,2 giờ trên RTX 3090 (1,26 bước/s, GPU dùng chung với lệnh đo), ngày 11/11/2026 |

Vì sao 10 000 bước: theo quy tắc đặt trước, `ct_abc` ở mốc 19 999 không hơn mốc 9 999, nên các bản so ở mốc 9 999. lr cố
định, không lịch giảm, nên mốc 9 999 của một lần chạy dài y hệt một lần chạy 10 000 bước.

**Loss train** (trung bình mỗi epoch):

| Epoch (bước) | 1 (1 218) | 4 (4 875) | 8 (9 751) |
|---|---|---|---|
| Tổng | 1,572 | 1,563 | 1,562 |
| Decoder (flow matching) | 0,269 | 0,266 | 0,268 |
| Prior | 0,987 | 0,985 | 0,984 |
| Độ dài | 0,315 | 0,312 | 0,310 |

Loss val trên 200 câu dự án: 1,418 ở mốc 4 999 và 1,433 ở mốc 9 999.

### 3.4. Kết quả

**Chưa có số đo khách quan (CER, SECS tâm) cho `ct_a`.** Máy thuê đã trả trước khi kịp đo; việc đo làm ở lần thuê sau. Những
gì đã có:

1. **Loss gần như phẳng**, chỉ giảm khoảng 0,6 % qua 8 epoch. Mô hình nền đã là điểm khởi đầu tốt. Giống mô hình nền, loss flow
   matching dao động theo nhiễu nên không dùng để đánh giá chất lượng; phải đo bằng CER và SECS.

2. **Đường mới của A đã được dùng, nhưng tín hiệu còn nhỏ.** Đo trực tiếp trong checkpoint:

   | | `ct_a` (10 000 bước) | `ct_abc` (20 000 bước) |
   |---|---|---|
   | Độ lớn (norm) lớp cuối của MLP, khởi tạo 0 | 4,02 | 6,24 |
   | Độ lớn đầu ra MLP, chế độ chỉ ID, 5 giọng | 2,8–3,5 | 3,7–4,5 |
   | Độ lớn time embedding mà nó được cộng vào (t = 0,1–0,9) | 243–284 | 243–287 |
   | Tỉ lệ đầu ra MLP / time embedding | khoảng 1,0–1,4 % | khoảng 1,3–1,9 % |

   Lớp cuối đã rời 0, và đầu ra khác nhau giữa 5 giọng (độ lệch quanh trung bình 2,0–2,5 ở `ct_a`). Vậy mô hình có dùng đường
   mới. Nhưng tín hiệu chỉ bằng khoảng 1 % độ lớn của time embedding, và tăng chậm theo số bước. Đây là ước lượng thô: mới tính
   phần ID của vector giọng (phần audio mẫu cần chạy encoder), và độ lớn không đồng nghĩa với tác dụng.

3. **Nghe trên demo:** `ct_abc` có cảm giác kém hơn `ct_a`. Điều này khớp với việc C làm CER tăng khoảng 1 điểm. Đây mới là cảm
   nhận, chưa phải số đo.

Để tham khảo, `ct_abc` (có A, thêm C, mốc 19 999), 200 câu val, chế độ chọn giọng: nhận dạng giọng 100 %, CER 4,2 % (audio
thật 3,3 %), SECS tâm 0,774 (audio thật 0,862), độ dài 0,95, ngừng 0,83. Zero-shot sau tinh chỉnh vẫn giữ SECS 0,945 và Hiệu
0,188–0,190, bằng mô hình nền.

### 3.5. Giải thích

**Vì sao cần A.** Thêm dữ liệu dạy mô hình **cái gì** cần học, nhưng không đổi **đường đi** của thông tin giọng trong mạng. Ba
dấu hiệu cho thấy đường đi này là nút thắt:

1. **Train thêm không giúp nữa.** Từ 150 000 bước, độ giống giọng của mô hình nền chỉ tăng 0,001 mỗi 25 000 bước.
2. **Người nhiều dữ liệu vẫn còn khoảng cách lớn** với audio thật (SECS tâm 0,733 so với 0,868, mục 2.5).
3. **Chế độ chỉ ID sai cả cao độ** (giọng nữ thành giọng trầm); thêm audio mẫu thì sửa được. Nghĩa là thông tin ID tới decoder
   chưa đủ mạnh.

Trong Matcha gốc, giọng chỉ được ghép **một lần** vào đầu vào U-Net, nên sau vài lớp tín hiệu có thể bị pha loãng. Ở chế độ
zero-shot (ID rỗng), decoder không nhận giọng trực tiếp chút nào, chỉ gián tiếp qua `μ`. Trong khi đó bước thời gian `t` được
đưa vào **mọi** khối resnet. Nghiên cứu TLA-SA cũng cho thấy trong TTS zero-shot dùng flow matching, thông tin giọng phân bố
không đều qua các lớp. Vì vậy A được kỳ vọng giúp nhiều nhất ở chế độ zero-shot.

**Kết quả hiện có nói gì.** Đường mới mới đóng góp khoảng 1 % độ lớn sau 10 000 bước. Nếu khi đo, `ct_a` không hơn
`ct_doi_chung`, thì có hai cách hiểu: hoặc ý tưởng A không có tác dụng, hoặc đường mới chưa được train đủ. Khởi tạo 0 cộng với
lr 1e-4 làm tín hiệu lớn lên chậm. Đề xuất để trao đổi, nếu cần tách hai cách hiểu này:

- lr riêng lớn hơn cho MLP của A;
- tinh chỉnh lâu hơn;
- hoặc khởi tạo lớp cuối khác 0 nhưng rất nhỏ.

### 3.6. Tiêu chí và việc còn lại

Tiêu chí đặt trước: **A đạt** khi SECS tâm (chế độ chọn giọng) tăng ít nhất 0,02 so với `ct_doi_chung` và CER không tăng quá
0,3 điểm, so theo cặp câu trên 200 câu val (Wilcoxon, hiệu chỉnh Holm). Ở chế độ zero-shot dùng cùng ngưỡng, thay SECS tâm
bằng SECS-WavLM.

Việc còn lại, làm ở lần thuê máy tới:
- đo `ct_a` ở mốc 9 999 (chọn giọng và zero-shot);
- train `ct_doi_chung` 10 000 bước rồi đo;
- cùng đợt đó: quét temperature độ dài cho C và đo CFG `w` = 2.

---

## 4. So với v2b: mô hình nền mang lại gì

v2b (20/10/2026) là Matcha-TTS gốc, chỉ đổi đầu vào sang tiếng Việt, train từ đầu khoảng 200 epoch trên dữ liệu dự án. Đợt
này huấn luyện trước một mô hình lai trên PhoAudiobook rồi mới tinh chỉnh trên dữ liệu dự án.

### 4.1. Hai cách làm

| | v2b | Mô hình nền + tinh chỉnh |
|---|---|---|
| Kiến trúc | Matcha gốc, chỉ có bảng ID | Thêm nhánh audio mẫu; A, B, C |
| Dữ liệu học tiếng Việt | 19,2 giờ, 6 186 câu, **6 người** | **879 giờ**, 275 804 câu, **710 người** |
| Lượt âm tiết trong dữ liệu train | 0,25 triệu | 10,6 triệu (gấp 42 lần) |
| Số dạng âm tiết khác nhau (gồm tên riêng, từ mượn) | 5 104 | 10 172 |
| Dữ liệu giọng dự án | Toàn bộ, mỗi câu thấy khoảng 200 lần | Tinh chỉnh 10 000–20 000 bước, mỗi câu thấy 16–33 lần |
| Chế độ sinh | Chỉ ID | Chọn giọng, chỉ ID, zero-shot |
| Đánh giá | Val của chính dữ liệu dự án | Thêm tập test công khai PAB-S, PAB-U (đã được tác giả bộ dữ liệu nghe sửa) |

### 4.2. Ưu điểm về dữ liệu

1. **Lượng và độ đa dạng người nói.** Gấp 46 lần số giờ và hơn 100 lần số người. Với 6 người, mô hình học cách đọc của đúng 6
   người đó. Với 710 người, mô hình học được phần chung của tiếng Việt, tách khỏi đặc điểm riêng của từng giọng. Đây là điều
   kiện để zero-shot làm được.
2. **Đa dạng điều kiện thu.** Dữ liệu dự án chỉ có vài kênh YouTube, hai giọng tin tức thu cùng một kênh, nên phong cách bị lẫn
   với kênh thu. PhoAudiobook có hàng trăm người, nhiều bộ thu khác nhau.
3. **Độ phủ văn bản.** Dữ liệu v2b không có 1,4 % số dạng âm tiết xuất hiện trong PAB-U (0,5 % số lượt): chủ yếu tên riêng và
   từ hiếm. PhoAudiobook phủ 100 %. Với văn bản thông thường, khác biệt này nhỏ.
4. **Đo được trên chuẩn công khai.** CER chấm bằng PhoWhisper-large như bài PhoAudiobook, trên tập test đã nghe sửa, nên so được
   với số đã công bố và với hệ thống khác (viXTTS sẽ đo trên PAB-U). v2b chỉ có số trên val của chính dữ liệu dự án.
5. **Dữ liệu dự án dùng hiệu quả hơn.** Phần tiếng Việt đã học từ trước, nên một giọng mới chỉ cần tinh chỉnh (khoảng 2 giờ GPU
   cho 10 000 bước) hoặc dùng zero-shot ngay, thay vì train lại từ đầu.

### 4.3. Ưu điểm về khả năng

- **Zero-shot**, v2b không làm được: với người chưa gặp, SECS 0,903 (trần 0,936), CER 1,0 % (PAB-U). Sau tinh chỉnh vẫn giữ
  nguyên (val_zs: SECS 0,945, Hiệu 0,190).
- **Một mô hình cho nhiều giọng:** 710 người PhoAudiobook và 5 giọng dự án trong cùng một bộ trọng số.

### 4.4. Trên 5 giọng dự án: ngang v2b, nhịp tốt hơn

Cùng 200 câu val, temperature 0,3, HiFi-GAN. Chỉ các chỉ số không phụ thuộc mô hình ASR và tâm giọng là so được trực tiếp:
v2b chấm bằng PhoWhisper-medium và tâm 30 clip, đợt này chấm bằng PhoWhisper-large và tâm 10 clip.

| Chỉ số | v2b | `ct_abc`, chỉ ID | `ct_abc`, ID + audio mẫu |
|---|---|---|---|
| SECS cặp (giống câu thật cùng nội dung, ECAPA) | 0,748 | 0,750 | 0,710 |
| Độ dài sinh/thật | 0,82 | 0,97 | 0,95 |
| Ngừng sinh/thật | 0,76 | 0,84 | 0,83 |
| CER sinh trừ CER thật (chỉ để tham khảo, khác mô hình ASR) | +1,9 điểm | +1,5 điểm | +0,9 điểm |

- **Độ giống giọng: ngang nhau**, chưa hơn. v2b là mô hình chuyên biệt, mỗi câu dự án được thấy khoảng 200 lần, nên với giọng
  có vài giờ dữ liệu, đây là mốc rất mạnh.
- **Nhịp đọc tốt hơn rõ** (độ dài 0,82 → 0,95–0,97). Phần này đến từ C, không phải từ mô hình nền; cần `ct_a` (không có C) để
  tách riêng.
- **Chế độ ID + audio mẫu cho SECS cặp thấp hơn chỉ ID** (0,710 so với 0,750), rõ nhất ở hong_nhung và manh_tuan, hai giọng có
  hai bộ thu: audio mẫu cố định lấy từ một bộ nên kéo giọng về bộ thu đó.
- Khi nghe trên demo, `ct_a` cũng không nghe hơn v2b. Khớp với bảng trên.

### 4.5. Chưa chứng minh được

Ưu điểm lớn nhất được kỳ vọng là **giọng mới với ít dữ liệu**, nhưng chưa đo. Trong mô hình nền, độ giống giọng phụ thuộc mạnh
vào số giờ của từng người (mục 2.5). Với v2b, giọng ít dữ liệu nhất là thuyminh (0,84 giờ) có SECS cặp thấp nhất, 0,597. Phép
thử tự nhiên: tinh chỉnh mô hình nền với thuyminh, hoặc với 5/15/30/60 phút của một giọng, rồi so với zero-shot và với v2b.

**Tóm lại:** so với v2b, mô hình nền chưa làm các giọng đã có vài giờ dữ liệu giống hơn. Nó thêm khả năng mới: zero-shot, một mô
hình cho nhiều giọng, khả năng thêm giọng mới chỉ với ít dữ liệu, và kết quả đo được trên chuẩn công khai. Kết hợp với C, nhịp
đọc gần người thật hơn rõ.
