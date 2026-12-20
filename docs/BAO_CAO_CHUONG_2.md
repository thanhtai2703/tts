# Chương 2. Cơ sở lý thuyết

<!-- Bản nháp 29/11/2026.
- Trích dẫn: [1]–[21] giữ đúng số của chương 1 (file BAO_CAO_KHOA_LUAN.md); [22]–[69] là tài liệu mới của chương này,
  đánh số theo thứ tự xuất hiện. Khi gộp danh mục chung thì đánh số lại một lần cho cả báo cáo.
  [73]–[79] bổ sung ngày 30/11/2026, cho mục 2.1.1–2.1.2. Chúng mang số sau [70]–[72] của chương 3, nên tạm thời không theo
  thứ tự xuất hiện; sẽ đánh số lại khi gộp. [80]–[90] bổ sung ngày 01/12/2026 để mọi công thức đều có nguồn, cũng tạm
  thời không theo thứ tự xuất hiện. Chưa xác minh được bản gốc của Nolan (2003) và nội dung khoảng tin cậy của ITU-T
  P.800.2, nên không trích hai tài liệu này.
- Số liệu của các bài báo đã đối chiếu với bản gốc ngày 29/11/2026: Matcha-TTS (arXiv 2309.03199v2, Bảng 1), P-Flow (bản
  NeurIPS 2023, Bảng 1, 2, 4, 9), HiFi-GAN (arXiv 2010.05646, Bảng 1, 4), F5-TTS (arXiv 2410.06885v3), XTTS
  (arXiv 2406.04904), VALL-E (arXiv 2301.02111), PhoAudiobook (arXiv 2506.01322v1, Bảng 1, 2), Mehta et al. (arXiv
  2406.05401), UTMOS (arXiv 2204.02152), thẻ mô hình viXTTS. Kiến trúc và siêu tham số Matcha-TTS đối chiếu thêm với mã nguồn
  tại commit bd4d90d.
- Chỗ trỏ sang chương khác theo bố cục 5 chương ngày 01/12/2026: 1 Tổng quan về đề tài, 2 Cơ sở lý thuyết, 3 Phương pháp
  nghiên cứu (dữ liệu, mô hình, ứng dụng), 4 Thực nghiệm và đánh giá, 5 Kết luận. "mục 3.x" trỏ vào phần dữ liệu đã viết
  (BAO_CAO_CHUONG_3.md); phần mô hình chưa viết nên chỉ trỏ tới chương.
- Hình 2.2, 2.3, 2.4, 2.6 tạo bằng `python matcha_prep/ve_hinh_chuong_2.py` (env matcha_demo, chỉ CPU), ảnh ở
  docs/hinh/chuong_2/ (đã chạy 01/12/2026; đoạn của Hình 2.2, 2.6 là hong_nhung_v2_001787, âm tiết 18–29). Hình 2.1, 2.5,
  2.7 là sơ đồ khối, "(Cần vẽ)" kèm mô tả, vẽ tay.
- Công thức viết bằng LaTeX ($...$); pandoc chuyển được sang phương trình của Word.
- Còn hai chỗ cần bổ sung tài liệu: năm tái bản của [27]; và 1–2 tài liệu về TTS tiếng Việt trước học sâu (mục 2.8.2). -->

Chương này trình bày nền tảng lý thuyết mà các chương sau sử dụng.

- **Mục 2.1** giới thiệu bài toán tổng hợp tiếng nói và cách biểu diễn âm thanh.
- **Mục 2.2** phân tích các đặc điểm của tiếng Việt ảnh hưởng trực tiếp đến TTS: âm tiết, thanh điệu, ngữ điệu, nhịp và
  chuẩn hóa văn bản.
- **Mục 2.3 và 2.4** trình bày họ mô hình sinh dựa trên dòng (flow) và mô hình Matcha-TTS [1], nền tảng của đề tài.
- **Mục 2.5** trình bày vocoder HiFi-GAN [4].
- **Mục 2.6 và 2.7** khảo sát các hướng tổng hợp nhiều giọng và zero-shot, mô hình hóa độ dài và classifier-free guidance.
  Đây là cơ sở của các sửa đổi ở chương 3.
- **Mục 2.8** tổng quan tình hình TTS tiếng Việt.
- **Mục 2.9** trình bày các phương pháp đánh giá được dùng ở chương 4.

## 2.1. Tổng quan về tổng hợp tiếng nói

### 2.1.1. Bài toán và chuỗi xử lý

Tổng hợp tiếng nói nhận đầu vào là một đoạn văn bản và sinh ra tín hiệu âm thanh của lời đọc đoạn văn bản đó. Cùng một câu
có thể được đọc theo rất nhiều cách khác nhau về tốc độ, chỗ ngừng, cao độ và âm sắc. Vì vậy đây là bài toán ánh xạ
**một-nhiều**: mô hình không có một đáp án duy nhất để học thuộc, mà phải sinh ra một cách đọc hợp lý trong số rất nhiều
cách đọc có thể.

Các hệ thống TTS dùng mạng nơ-ron hiện nay thường chia bài toán thành ba tầng [22], [73] (Hình 2.1):

1. **Xử lý văn bản.** Văn bản thô được chuẩn hóa thành dạng chữ đọc được: số, ngày tháng và chữ viết tắt được viết thành
   chữ. Sau đó chữ được chuyển sang chuỗi âm vị (grapheme-to-phoneme, G2P).
2. **Mô hình âm học.** Từ chuỗi âm vị và thông tin về người nói, mô hình sinh ra một biểu diễn âm học trung gian, thường là
   mel-spectrogram (mục 2.1.2). Tầng này quyết định nội dung, nhịp, ngữ điệu và phần lớn âm sắc của lời đọc.
3. **Vocoder.** Mel-spectrogram được chuyển thành dạng sóng âm thanh.

Một số mô hình như VITS [9] gộp tầng 2 và tầng 3 thành một mạng huấn luyện đầu-cuối. Đề tài giữ cách chia hai tầng
(Matcha-TTS cho mô hình âm học, HiFi-GAN cho vocoder) vì hai lý do:

- **Tách được lỗi của từng tầng.** Đưa mel-spectrogram tính từ audio thật qua vocoder cho biết chất lượng cao nhất mà
  vocoder đạt được. Phần chênh lệch còn lại giữa audio sinh ra và mốc này thuộc về mô hình âm học.
- **Tinh chỉnh vocoder riêng được**, không phải huấn luyện lại mô hình âm học (mục 2.5.5).

> **Hình 2.1.** Chuỗi xử lý TTS hai tầng mô hình. *(Cần vẽ: văn bản thô → chuẩn hóa văn bản → chuỗi âm vị IPA → mô hình
> âm học, nhận thêm ID giọng hoặc audio mẫu → mel-spectrogram → vocoder → sóng âm.)*

### 2.1.2. Biểu diễn âm thanh bằng mel-spectrogram

Tín hiệu âm thanh số là một chuỗi mẫu biên độ, ví dụ 22 050 mẫu mỗi giây. Chuỗi này quá dài và chứa nhiều chi tiết không cần
cho việc nghe hiểu, nên mô hình âm học thường sinh một biểu diễn gọn hơn là mel-spectrogram. Mel-spectrogram được tính qua
ba bước [74]:

1. **Biến đổi Fourier thời gian ngắn (STFT) [75].** Tín hiệu được chia thành các khung ngắn chồng lên nhau. Mỗi khung được
   nhân với một hàm cửa sổ rồi tính phổ biên độ.
2. **Lọc theo thang mel.** Phổ biên độ đi qua một dãy bộ lọc tam giác đặt đều trên thang mel [76]. Thang mel mô phỏng cảm
   nhận cao độ của tai người: tai phân biệt tốt ở tần số thấp và kém dần ở tần số cao [23]. Một công thức thường dùng để
   đổi tần số $f$ (Hz) sang mel là $m = 2595 \log_{10}(1 + f/700)$ [77]. Thư viện librosa [78], mà mã của HiFi-GAN và
   Matcha-TTS dùng để tạo dãy bộ lọc, mặc định theo một biến thể khác của Slaney [79]: thang tuyến tính dưới 1 000 Hz và
   logarit trên 1 000 Hz. Đề tài giữ nguyên mặc định này để khớp với vocoder huấn luyện sẵn.
3. **Lấy logarit** để nén dải động, vì cảm nhận độ to của tai gần với thang logarit [76].

Kết quả là một ma trận $Y \in \mathbb{R}^{80 \times T}$: mỗi cột là một khung thời gian, mỗi hàng là năng lượng (theo log)
của một dải mel. Bảng 2.1 ghi các tham số mà đề tài sử dụng. Đây cũng là cấu hình của HiFi-GAN [4], Matcha-TTS [1] và
P-Flow [16], nên mô hình âm học và vocoder huấn luyện sẵn dùng chung được với nhau.

**Bảng 2.1.** Tham số tính mel-spectrogram

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| Tần số lấy mẫu | 22 050 Hz | |
| Độ dài cửa sổ, số điểm FFT | 1 024 mẫu | ≈ 46,4 ms |
| Bước nhảy giữa hai khung | 256 mẫu | ≈ 11,6 ms; 1 giây ≈ 86 khung |
| Số dải mel | 80 | |
| Dải tần | 0–8 000 Hz | |
| Nén dải động | $\ln(\max(x, 10^{-5}))$ | |
| Chuẩn hóa | Trừ trung bình, chia độ lệch chuẩn của tập huấn luyện | Hai giá trị cố định, lưu trong checkpoint |

Với cấu hình này, 3 giây âm thanh tương ứng $\lceil 3 \cdot 22050 / 256 \rceil = 259$ khung. Đây đúng là độ dài audio mẫu
mà P-Flow sử dụng [16] (mục 2.6.3).

Mel-spectrogram có hai đặc điểm cần lưu ý:

- **Không khôi phục được dạng sóng bằng phép biến đổi ngược đơn giản**, vì mel-spectrogram đã bỏ thông tin pha và gộp các
  tần số gần nhau. Đó là lý do cần vocoder.
- **Không có một chiều riêng cho cao độ (F0).** F0 chỉ thể hiện gián tiếp qua vị trí các họa âm trên trục tần số. Với tiếng
  Việt, điểm này quan trọng: mô hình âm học phải tự học cách đặt họa âm cho đúng thì thanh điệu mới đúng (mục 2.2.2).

Hình 2.2 xếp ba cách biểu diễn của cùng một đoạn audio thẳng hàng theo thời gian, để thấy mỗi cách cho biết điều gì:

- **Dạng sóng (trên cùng)** chỉ cho thấy biên độ lên xuống. Mỗi âm tiết là một cụm dao động; chỗ ngừng sau dấu phẩy
  (khoảng 1,6–2,0 s) gần như là một đường thẳng.
- **Mel-spectrogram (giữa)** cho thấy năng lượng ở từng dải tần theo thời gian; màu càng sáng, năng lượng càng lớn. Ở
  nguyên âm, các vạch sáng nằm ngang ở phần dưới là họa âm, tức các bội số của F0. Khi F0 đi lên, như ở chữ *đã* (khoảng
  0,8–1,0 s), các vạch cùng cong lên và giãn xa nhau. Phụ âm *s* của *sở* (khoảng 0,49–0,58 s) không có vạch họa âm, chỉ có
  một lớp năng lượng mờ ở tần số cao. Chỗ ngừng có màu tối.
- **Đường F0 (dưới cùng)** chỉ có ở đoạn dây thanh rung; phụ âm vô thanh như *s* và chỗ ngừng không có chấm F0. Mỗi thanh
  có một dáng riêng: *hắn* (sắc) đi lên; *khổ*, *sở* (hỏi) đi xuống; *đã* (ngã) hơi trũng rồi vọt lên; *lâu* (ngang) giữ
  mức cao rồi hạ ở cuối; *rồi* (huyền) thấp và đi xuống nhẹ; *nhịn*, *nhục* (nặng) kết thúc bằng một đoạn rơi nhanh.

Cụm "đã lâu rồi" xuất hiện hai lần. Lần nào *lâu* cũng giữ mức rồi hạ ở cuối, *rồi* cũng thấp và đi xuống. Nhưng ở lần thứ
hai, *đã* và *lâu* cao hơn lần đầu khoảng 20–30 Hz, và đỉnh F0 của *đã* đến sớm hơn. Như vậy cùng một chữ, cùng một thanh,
đường F0 vẫn thay đổi theo vị trí trong câu, tức là theo ngữ điệu (mục 2.2.3). Hình cũng minh họa điểm vừa nêu ở trên: F0
không có một hàng riêng trong mel-spectrogram, mà nằm trong vị trí và khoảng cách của các vạch họa âm.

![Hình 2.2](hinh/chuong_2/hinh_2_2.png)

> **Hình 2.2.** Dạng sóng, mel-spectrogram và đường F0 của đoạn sách nói "hắn khổ sở đã lâu rồi, nhịn nhục cũng đã lâu
> rồi" (khoảng 3,5 s, giọng Hồng Nhung); đoạn này có đủ sáu thanh. Mel-spectrogram
> tính theo tham số ở Bảng 2.1; trục tung ghi tần số trung tâm của dải mel, nên các dải ở tần số thấp nằm dày hơn. F0 trích
> bằng Praat [65]; mỗi chấm F0 được tô màu theo thanh của âm tiết chứa nó. Vạch trắng và nền xám đánh dấu ranh giới âm tiết,
> lấy từ căn chỉnh MAS (mục 2.4.3).

### 2.1.3. Mô hình tự hồi quy và không tự hồi quy

Theo cách sinh chuỗi đầu ra, mô hình âm học chia thành hai nhóm. Bảng 2.2 tóm tắt sự khác nhau.

**Mô hình tự hồi quy.** Mô hình sinh từng phần tử của đầu ra dựa trên các phần tử đã sinh trước đó.

- Tacotron 2 [24] sinh mel-spectrogram từng khung. Nó dùng cơ chế chú ý (attention) để quyết định đang đọc tới âm vị nào và
  dự đoán khi nào dừng.
- Các mô hình zero-shot quy mô lớn như VALL-E [17] và XTTS [15] cũng tự hồi quy. Chúng sinh từng mã âm thanh rời rạc, giống
  như một mô hình ngôn ngữ sinh từng từ.

Cách sinh này linh hoạt và cho ngữ điệu tự nhiên, nhưng có hai nhược điểm:

- **Chậm**, vì các bước phải chạy tuần tự.
- **Kém ổn định.** Khi cơ chế chú ý hoặc quyết định dừng sai, mô hình có thể đọc lặp, bỏ chữ hoặc sinh thừa. Ví dụ, trên
  tập câu ngắn VIVOS, hai mô hình dựa trên XTTS-v2 có tỉ lệ lỗi từ tới 37,81 %, vì thường sinh ra phần âm thanh thừa ở cuối
  câu [11].

**Mô hình không tự hồi quy.** Mô hình sinh toàn bộ chuỗi khung cùng một lúc. Để làm được, nó phải biết trước mỗi âm vị kéo
dài bao nhiêu khung.

- FastSpeech 2 [25] lấy độ dài âm vị từ một công cụ căn chỉnh bên ngoài, và thêm các bộ dự đoán cao độ, năng lượng.
- Glow-TTS [2] tự tìm căn chỉnh trong lúc huấn luyện bằng thuật toán tìm căn chỉnh đơn điệu (MAS, mục 2.4.3). Grad-TTS [26],
  VITS [9] và Matcha-TTS [1] cũng dùng MAS.

Độ dài của từng âm vị là một đại lượng tường minh, nên mô hình không thể bỏ hay lặp âm vị, và nhịp đọc đo được, chỉnh được
trực tiếp. Đổi lại, dự đoán độ dài trở thành một bài toán riêng, và cách giải bài toán này ảnh hưởng lớn đến nhịp đọc
(mục 2.7).

**Bảng 2.2.** So sánh hai nhóm mô hình âm học

| | Tự hồi quy | Không tự hồi quy |
|---|---|---|
| Ví dụ | Tacotron 2, VALL-E, XTTS | FastSpeech 2, Glow-TTS, Grad-TTS, VITS, Matcha-TTS, P-Flow, F5-TTS |
| Cách sinh | Tuần tự, từng khung hoặc từng mã | Song song, mọi khung cùng lúc |
| Căn chỉnh văn bản với âm thanh | Ngầm, qua cơ chế chú ý | Tường minh, qua độ dài từng âm vị (F5-TTS chỉ cần tổng độ dài, mục 2.6.3) |
| Lỗi đặc trưng | Lặp, bỏ chữ, không dừng | Nhịp đều, khoảng ngừng bị rút ngắn khi bộ dự đoán độ dài kém |
| Điều khiển nhịp | Gián tiếp | Trực tiếp, qua độ dài |

## 2.2. Đặc điểm tiếng Việt liên quan đến tổng hợp tiếng nói

### 2.2.1. Âm tiết

Tiếng Việt là ngôn ngữ đơn lập: từ không biến đổi hình thái, và đơn vị cơ bản là âm tiết. Trên chữ viết, các âm tiết cách
nhau bằng khoảng trắng. Vì vậy khi đánh giá bằng tỉ lệ lỗi từ (WER), mỗi "từ" thực chất là một âm tiết (mục 2.9.2).

Theo mô tả truyền thống [27], một âm tiết tiếng Việt có tối đa năm thành phần:

- thanh điệu, bao trùm toàn âm tiết;
- âm đầu;
- phần vần, gồm âm đệm, âm chính và âm cuối.

Âm chính và thanh điệu luôn có mặt, các thành phần còn lại có thể vắng. Theo ký hiệu ngữ âm học, cấu trúc này được viết là
$(C_1)(w)V(G|C_2)+T$ [28], trong đó:

- $C_1$ là phụ âm đầu;
- $w$ là âm đệm, một bán nguyên âm;
- $V$ là nguyên âm chính, có thể là nguyên âm đôi như *iê*, *uô*, *ươ*;
- $G$ hoặc $C_2$ là âm cuối: bán nguyên âm /j/, /w/, hoặc một phụ âm mũi hay phụ âm tắc vô thanh;
- $T$ là thanh.

Cấu trúc âm tiết rõ ràng có hai hệ quả cho TTS:

- **Ranh giới âm tiết xác định được từ văn bản**, nên các phép đo theo từng âm tiết (thời lượng, đường cao độ) thực hiện
  được một cách nhất quán (mục 2.9.4, 2.9.5).
- **Mỗi âm tiết mang một thanh** mà mô hình phải tái tạo đúng, ngoài các âm vị của nó.

### 2.2.2. Thanh điệu

Tiếng Việt chuẩn phía Bắc có sáu thanh (Bảng 2.3). Thanh phân biệt nghĩa từ vựng: *ma, mà, má, mả, mã, mạ* là sáu từ khác
nhau. Thanh chủ yếu được nhận biết qua đường nét cao độ (F0): mức cao hay thấp, đi ngang, đi lên hay đi xuống.

Tuy vậy, các nghiên cứu ngữ âm thực nghiệm cho thấy thanh tiếng Việt không chỉ là F0 [29], [30]. Chất giọng (phonation) và
độ dài cũng góp phần:

- Thanh ngã có một chỗ thắt thanh hầu ở giữa âm tiết.
- Thanh nặng thường ngắn hơn các thanh khác và kết thúc bằng tắc thanh hầu.
- Thanh huyền có thể kèm giọng thở.
- Âm tiết kết thúc bằng phụ âm tắc vô thanh (*-p, -t, -c, -ch*) chỉ mang được thanh sắc hoặc thanh nặng [28].

**Bảng 2.3.** Sáu thanh của tiếng Việt phía Bắc. Thang Chao chia cao độ từ 1 (thấp nhất) đến 5 (cao nhất); ký hiệu ˀ, ʔ
chỉ thanh quản hóa. Giá trị cụ thể khác nhau đôi chút giữa các nghiên cứu [28]–[30].

| Thanh | Ví dụ | Đường nét F0 | Thang Chao (xấp xỉ) | Chất giọng |
|---|---|---|---|---|
| Ngang | ma | Đi ngang, mức trung | 33 | Bình thường |
| Huyền | mà | Thấp, đi xuống nhẹ | 21 | Có thể kèm giọng thở |
| Sắc | má | Đi lên | 35 | Bình thường, có thể căng |
| Hỏi | mả | Đi xuống thấp, có thể vòng lên ở cuối | 313 hoặc 31 | Thay đổi theo người nói |
| Ngã | mã | Đi lên, bị ngắt ở giữa | 3ˀ5 | Thắt thanh hầu giữa âm tiết |
| Nặng | mạ | Thấp, đi xuống, ngắn | 3ˀ2ʔ hoặc 21ʔ | Kết thúc bằng tắc thanh hầu |

Đặc điểm này dẫn đến ba yêu cầu khi xây dựng và đánh giá TTS tiếng Việt:

1. **Sai thanh là sai nghĩa.** Một câu có âm sắc và nhịp tốt nhưng lệch đường nét F0 ở vài âm tiết vẫn có thể bị hiểu
   sai. Vì vậy ngoài tỉ lệ lỗi từ, cần đo cả cao độ (mục 2.9.4).
2. **Mô hình phải tự học F0 từ mel-spectrogram.** Như đã nói ở mục 2.1.2, mel-spectrogram không có chiều F0 riêng. Mô hình
   âm học phải tự học cách đặt họa âm để tạo đúng đường cao độ của từng thanh, đồng thời giữ âm sắc và ngữ điệu của người
   đọc.
3. **Đo F0 ở thanh ngã và thanh nặng kém tin cậy hơn.** Ở đoạn thanh quản hóa, dây thanh dao động không đều, nên thuật toán
   trích F0 dễ báo nhầm là vô thanh hoặc nhảy quãng tám (mục 2.9.4). Sai số đo ở hai thanh này thường lớn hơn ở các thanh
   khác, kể cả trên audio thật. Cần tính đến điều này khi so sánh kết quả giữa các thanh.

Hình 2.3 đối chiếu Bảng 2.3 với số đo trên dữ liệu của đề tài. Trục tung tính bằng nửa cung so với trung vị F0 của giọng
(194,6 Hz với Hồng Nhung); tăng 12 nửa cung là tần số tăng gấp đôi. Đổi sang nửa cung giúp so được các giọng có mức cao độ
khác nhau, và gần với cách tai cảm nhận cao độ hơn là Hz [80]. Đọc hình như sau:

- **Hai nhóm.** Ngang, sắc, ngã nằm trên mức trung vị. Huyền, hỏi, nặng bắt đầu gần mức trung vị rồi đi xuống dưới.
- **Sắc và ngã khác nhau ở lúc đi lên.** Sắc đi lên gần như ngay từ đầu âm tiết. Ngã giữ mức thấp hơn trong khoảng một phần
  ba đầu rồi mới vọt lên; đến cuối, ngã chỉ thấp hơn sắc chưa tới 1 nửa cung.
- **Huyền, nặng, hỏi khác nhau ở độ dốc và điểm thấp nhất.** Huyền đi xuống từ từ, nặng đi xuống nhanh hơn. Hỏi xuống thấp
  nhất (khoảng −3,7 nửa cung) và chỉ vòng lên rất nhẹ ở cuối, gần với dạng 31 hơn dạng 313 ở Bảng 2.3. Mức cuối của huyền
  và nặng gần như bằng nhau, nên ngoài độ dốc, chất giọng (giọng thở ở huyền, tắc thanh hầu ở nặng) góp phần phân biệt hai
  thanh này, như đã nêu ở trên.
- **Ngang không hoàn toàn bằng phẳng**: bắt đầu ở khoảng +2,3 nửa cung rồi hạ dần khoảng 2 nửa cung. Bảng 2.3 mô tả thanh
  khi đọc riêng từng tiếng. Ở đây âm tiết nằm trong lời đọc liền, nên cao độ còn chịu ảnh hưởng của âm tiết đứng trước,
  đứng sau và của ngữ điệu cả câu (mục 2.2.3).
- **Chỗ ngắt giữa âm tiết của thanh ngã không hiện trên hình**, vì khung vô thanh đã được nội suy và đường vẽ là trung bình
  của 402 âm tiết.

Hình (b) vẽ theo thời gian thật: phần hữu thanh trung bình dài từ 127 ms (ngang) đến 158 ms (huyền). Số đo này chỉ tính phần
hữu thanh và đã bỏ các âm tiết kết thúc bằng *-p, -t, -c, -ch*, vốn chỉ mang thanh sắc hoặc nặng, nên chưa dùng để kết luận
về độ dài của từng thanh.

![Hình 2.3](hinh/chuong_2/hinh_2_3.png)

> **Hình 2.3.** Đường F0 trung bình của sáu thanh, giọng Hồng Nhung, đo trên 300 câu huấn luyện; $n$ là số âm tiết của mỗi
> thanh. F0 trích bằng Praat [65], đổi sang nửa cung so với trung vị F0 của giọng và tính trên phần hữu thanh của âm tiết.
> Khung vô thanh ở giữa âm tiết, thường gặp ở thanh ngã và nặng, được nội suy. (a) Thời gian chuẩn hóa về 0–1, như cách làm của ProsodyPro [81]. (b) Thời gian
> thật: mỗi đường được kéo theo độ dài trung bình của thanh đó. Chỉ dùng âm tiết ở giữa cụm, không kết thúc bằng *-p, -t, -c,
> -ch*; ranh giới âm tiết lấy từ căn chỉnh MAS (mục 2.4.3).

### 2.2.3. Ngữ điệu, nhịp điệu và ngắt nghỉ

**Ngữ điệu.** Trong ngôn ngữ có thanh điệu, ngữ điệu của câu và thanh của từng âm tiết cùng nằm trên một đường F0. Ở tiếng
Việt, ngữ điệu không thay đổi được đường nét của thanh. Nó thể hiện chủ yếu qua [31]:

- nâng hoặc hạ âm vực chung;
- mở rộng hoặc thu hẹp dải cao độ;
- thay đổi độ dài và cường độ của âm tiết, nhất là âm tiết cuối câu;
- các tiểu từ tình thái cuối câu như *à*, *nhé*, *chứ*.

Từ đây có hai hệ quả:

- Một cách đọc truyện nhiều cảm xúc, với âm vực lên xuống mạnh, đặt ra câu hỏi: mô hình có còn giữ được đường nét của từng
  thanh không? Đây là câu hỏi RQ2.
- Khi đo thanh điệu, cần tách phần đường nét khỏi phần âm vực, bằng cách chuẩn hóa F0 theo mức trung bình của người đọc
  trước khi so sánh (mục 2.9.4).

**Nhịp đọc** gồm tốc độ đọc (số âm tiết mỗi giây), độ dài tương đối của các âm tiết và cách ngắt nghỉ. Âm tiết đứng cuối
một cụm ngữ điệu, ngay trước chỗ ngừng, thường được kéo dài. Chỗ ngừng thường trùng với ranh giới cú pháp và dấu câu, nhưng
người đọc còn ngừng theo ý đồ diễn đạt:

- Kể chuyện thường ngừng nhiều và lâu hơn, để tạo không khí.
- Đọc tin thì nhanh hơn và ít ngừng hơn.

Số liệu trên dữ liệu của đề tài ở mục 3.8 cũng cho thấy đúng xu hướng này. Phong cách đọc vì vậy biểu hiện rõ nhất ở nhịp
và khoảng ngừng, cùng với âm vực và dải cao độ.

Với TTS, điều này có hai hệ quả:

- **Thông tin về chỗ ngừng phải có trong đầu vào**, chủ yếu qua dấu câu. Văn bản do hệ thống nhận dạng tiếng nói tạo ra
  thường thiếu dấu câu, nên mô hình học trên văn bản đó sẽ không biết chỗ nào cần ngừng (mục 3.4.2).
- **Mô hình độ dài phải tái tạo được phân bố của khoảng ngừng**, chứ không chỉ tốc độ đọc trung bình (mục 2.7).

### 2.2.4. Chuẩn hóa văn bản và chuyển chữ sang âm vị

**Chuẩn hóa văn bản.** Văn bản thực tế chứa nhiều thành phần không đọc trực tiếp theo chính tả được, gọi chung là từ không
chuẩn [32]:

- số (*2026*), ngày tháng (*15/9*), giờ, đơn vị đo;
- chữ viết tắt (*TP.*, *UBND*);
- ký hiệu (*%*, *&*);
- từ nước ngoài.

Bộ chuẩn hóa phải chuyển các thành phần này thành chữ đọc được, ví dụ *15/9/2026* thành *mười lăm tháng chín năm hai nghìn
không trăm hai mươi sáu*. Nhiều trường hợp cần ngữ cảnh mới đọc đúng: *1/2* có thể là ngày mùng một tháng hai, cũng có thể
là một phần hai. Lỗi ở bước này đi thẳng vào lời đọc, và không mô hình âm học nào sửa được.

**Chuyển chữ sang âm vị.** Chữ Quốc ngữ khá sát với cách phát âm, nên có thể chuyển bằng luật. Tuy vậy, quan hệ chữ–âm
không hoàn toàn một-một, và phụ thuộc phương ngữ [28]:

- Ba chữ *c*, *k*, *q* cùng ghi âm /k/.
- Ở giọng Hà Nội, *d*, *gi*, *r* cùng đọc thành /z/; *ch* và *tr* nhập làm một; *s* và *x* cũng vậy.

Đề tài dùng eSpeak NG [33], một bộ tổng hợp tiếng nói mã nguồn mở có sẵn luật chuyển chữ sang âm vị cho tiếng Việt. eSpeak
NG cho ra chuỗi ký hiệu IPA có dấu thanh. Biến thể `vi` theo giọng Bắc; ngoài ra còn hai biến thể cho giọng miền Trung và
miền Nam. Có hai giới hạn cần lưu ý:

- Kết quả có thể thay đổi theo phiên bản, nên phiên bản phải được cố định trong suốt đề tài.
- Từ nước ngoài được đọc theo luật riêng của eSpeak NG, có thể khác hẳn cách người Việt phát âm từ đó (mục 3.4.3).

Chuỗi ký hiệu IPA là đầu vào của mô hình âm học. Theo cách làm của Glow-TTS [2] và VITS [9], Matcha-TTS chèn một ký hiệu
trống giữa mọi cặp ký hiệu liền nhau. Các ký hiệu trống tạo thêm chỗ để mô hình gán phần chuyển tiếp giữa hai âm.

### 2.2.5. Phương ngữ

Tiếng Việt thường được chia thành ba vùng phương ngữ lớn: Bắc, Trung và Nam. Các phương ngữ khác nhau ở hệ thanh, ở một số
phụ âm đầu và âm cuối, và ở từ vựng. Ví dụ, phần lớn người nói miền Nam không phân biệt thanh hỏi và thanh ngã [34]. Nhiều
phương ngữ miền Trung, nhất là vùng Bắc Trung Bộ, có hệ thanh khác đáng kể so với giọng Bắc.

Bộ chuyển âm vị của đề tài theo giọng Bắc. Vì vậy, muốn tái tạo đúng một giọng địa phương, mô hình phải tự học cách phát âm
của vùng đó từ chính dữ liệu của giọng ấy. Đây là lý do giọng địa phương chỉ là phần mở rộng của đề tài (mục 1.5).

## 2.3. Mô hình sinh: từ flow chuẩn hóa đến flow matching

### 2.3.1. Mô hình sinh có điều kiện

Gọi $x$ là mel-spectrogram cần sinh và $c$ là điều kiện (chuỗi âm vị, người nói). Do quan hệ một-nhiều nói ở mục 2.1.1, nếu
huấn luyện một mô hình hồi quy $x$ theo $c$ bằng sai số bình phương, mô hình sẽ học giá trị trung bình
$\mathbb{E}[x \mid c]$ của mọi cách đọc có thể. Mel-spectrogram trung bình như vậy bị nhòe và thiếu chi tiết, nghe đều và
đục.

Mô hình sinh giải quyết vấn đề này bằng cách học cả phân bố $p(x \mid c)$ rồi lấy mẫu từ phân bố đó. Mỗi lần lấy mẫu cho ra
một cách đọc cụ thể và sắc nét. Ba họ mô hình sinh liên quan trực tiếp đến đề tài được trình bày dưới đây.

### 2.3.2. Flow chuẩn hóa

Flow chuẩn hóa (normalizing flow) [35] biến một phân bố đơn giản, ví dụ phân bố chuẩn $z \sim \mathcal{N}(0, I)$, thành phân
bố dữ liệu qua một chuỗi phép biến đổi khả nghịch $x = f(z)$. Nhờ công thức đổi biến, mật độ của dữ liệu tính được chính
xác:

$$\log p(x) = \log p(z) - \log \left| \det \frac{\partial f}{\partial z} \right|.$$

Mô hình được huấn luyện bằng cách cực đại hóa trực tiếp $\log p(x)$. Glow-TTS [2] dùng một flow chuẩn hóa dạng Glow [36] làm
bộ giải mã. Hạn chế của cách này là mọi lớp phải khả nghịch và có định thức Jacobian dễ tính. Kiến trúc vì vậy bị ràng buộc,
và mô hình thường phải lớn mới đủ mạnh.

### 2.3.3. Mô hình khuếch tán

Mô hình khuếch tán [37], [38] định nghĩa một quá trình thêm nhiễu dần vào dữ liệu cho đến khi chỉ còn nhiễu thuần, rồi học
quá trình ngược lại để khử nhiễu từng bước. Song et al. [38] chỉ ra rằng quá trình này viết được dưới dạng phương trình vi
phân ngẫu nhiên. Ứng với nó có một phương trình vi phân thường (ODE) cho cùng các phân bố trung gian. Khi đó, sinh mẫu tương
đương với giải ODE từ nhiễu về dữ liệu.

Grad-TTS [26] áp dụng mô hình khuếch tán cho bộ giải mã TTS, với nhiễu xuất phát có trung bình bằng đầu ra của bộ mã hóa
văn bản. Mô hình khuếch tán cho chất lượng cao và không bị ràng buộc kiến trúc như flow chuẩn hóa. Nhược điểm là đường đi từ
nhiễu tới dữ liệu cong, nên cần nhiều bước giải mới đạt chất lượng tốt. Trên tập LJSpeech, Grad-TTS với 10 bước đạt MOS 3,49,
trong khi Matcha-TTS với cùng số bước đạt 3,84 [1].

### 2.3.4. Flow liên tục và flow matching

Flow chuẩn hóa liên tục (CNF) [39] mô tả phép biến đổi từ nhiễu sang dữ liệu bằng một ODE theo thời gian $t \in [0, 1]$:

$$\frac{dx_t}{dt} = v_\theta(x_t, t), \qquad x_0 \sim p_0 = \mathcal{N}(0, I),$$

trong đó trường vận tốc $v_\theta$ là một mạng nơ-ron. Nghiệm tại $t = 1$ là một mẫu của phân bố dữ liệu $p_1$. Huấn luyện
CNF bằng cực đại hóa khả năng đòi hỏi phải giải ODE ngay trong lúc huấn luyện, rất tốn kém.

Flow matching [3] tránh được việc này. Ý tưởng là chọn trước một *đường đi xác suất* $p_t$ nối $p_0$ với $p_1$, cùng trường
vận tốc $u_t$ sinh ra đường đi đó, rồi huấn luyện $v_\theta$ khớp trực tiếp với $u_t$ bằng hồi quy. Trường $u_t$ của toàn
bộ phân bố không tính được. Tuy nhiên, Lipman et al. [3] chứng minh rằng chỉ cần khớp trường vận tốc *có điều kiện* theo
từng mẫu dữ liệu $x_1$ là đủ, vì gradient của hai bài toán như nhau. Hàm mất mát conditional flow matching (CFM) là

$$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t,\; x_1 \sim q(x_1),\; x_0 \sim p_0}
\left\| v_\theta\big(\psi_t(x_0 \mid x_1), t\big) - u_t\big(\psi_t(x_0 \mid x_1) \mid x_1\big) \right\|^2,$$

với $t \sim \mathcal{U}[0, 1]$, và $\psi_t(x_0 \mid x_1)$ là điểm trên đường đi tại thời điểm $t$. Mỗi bước huấn luyện chỉ
cần lấy một mẫu dữ liệu, một mẫu nhiễu và một thời điểm, không phải giải ODE.

### 2.3.5. Đường đi vận chuyển tối ưu (OT-CFM)

Lipman et al. [3] đề xuất một đường đi đơn giản: đoạn thẳng từ nhiễu đến dữ liệu, đi với vận tốc không đổi. Đường đi này là
nghiệm của bài toán vận chuyển tối ưu giữa phân bố nhiễu và một phân bố chuẩn rất hẹp quanh $x_1$:

$$\psi_t(x_0) = \big(1 - (1 - \sigma_{\min})\,t\big)\,x_0 + t\,x_1, \qquad u_t = x_1 - (1 - \sigma_{\min})\,x_0,$$

trong đó $\sigma_{\min}$ là một hằng số nhỏ ($10^{-4}$ trong Matcha-TTS [1]). Matcha-TTS gọi hàm mất mát với đường đi này
là OT-CFM, và lấy $x_0$, $x_1$ độc lập với nhau. Cần phân biệt với Tong et al. [40]: nhóm này dùng cùng tên OT-CFM cho biến
thể ghép cặp nhiễu với dữ liệu bằng vận chuyển tối ưu trên từng minibatch.

Vì đường đi là đường thẳng, vận tốc mục tiêu không đổi dọc theo đường đi, nên ODE dễ giải: chỉ vài bước Euler đã cho kết quả
tốt (Hình 2.4). Lấy mẫu với $N$ bước Euler như sau [1]:

$$x_{t + 1/N} = x_t + \frac{1}{N}\, v_\theta(x_t, t), \qquad x_0 \sim \mathcal{N}(0, \tau^2 I),$$

trong đó $\tau$ là *temperature*, hệ số nhân với độ lệch chuẩn của nhiễu xuất phát.

- $\tau$ nhỏ cho mẫu gần "trung bình" hơn, ổn định và rõ hơn.
- $\tau$ lớn cho mẫu đa dạng hơn, nhưng dễ lỗi hơn.

Matcha-TTS chỉ với 2 bước Euler đã có tỉ lệ lỗi từ thấp hơn Grad-TTS 10 bước: 2,34 % so với 3,44 % trên LJSpeech [1].

Hình 2.4 minh họa vì sao đường thẳng cần ít bước hơn. Để vẽ được trên giấy, mô phỏng dùng điểm hai chiều thay cho
mel-spectrogram (vốn có 80 × T chiều): 6 điểm nhiễu $x_0$ (chấm rỗng), mỗi điểm đi tới một điểm dữ liệu $x_1$ (chấm đặc).
Nét liền là đường đi đúng; nét đứt là kết quả giải bằng 4 bước Euler, mỗi chấm cam là vị trí sau một bước. Mỗi bước Euler
đi thẳng theo vận tốc tại điểm đầu bước, tức là coi vận tốc không đổi trong suốt bước đó.

- **(a) Mô hình khuếch tán:** đường đi uốn cong khi gần tới $x_1$. Bước cuối vẫn đi theo hướng cũ nên vượt ra ngoài $x_1$;
  trong mô phỏng này điểm cuối lệch trung bình 0,51, trong khi nhiễu xuất phát có độ lệch chuẩn 1. Muốn bám theo đường cong
  thì phải chia thành nhiều bước nhỏ hơn, tức là sinh chậm hơn.
- **(b) OT-CFM:** vận tốc không đổi trên cả đoạn thẳng, nên mỗi bước Euler nằm đúng trên đường đi và bước cuối tới đúng
  $x_1$.

Hình vẽ cho từng cặp $x_0$, $x_1$ biết trước. Khi sinh, mô hình không biết trước $x_1$: vận tốc mà $v_\theta$ học được là
trung bình trên mọi $x_1$ có thể (mục 2.3.4). Vì vậy đường đi lúc sinh không hoàn toàn thẳng và vẫn cần vài bước, như kết quả
2 bước nêu ở trên.

![Hình 2.4](hinh/chuong_2/hinh_2_4.png)

> **Hình 2.4.** Đường đi từ nhiễu $x_0$ đến dữ liệu $x_1$ trong một mô phỏng hai chiều, với từng cặp $x_0$, $x_1$ cho
> trước. (a) Đường đi của mô hình khuếch tán, theo công thức của Lipman et al. [3]: đường cong và vận tốc thay đổi dọc
> đường, nên giải bằng 4 bước Euler (nét đứt) không tới đúng $x_1$. (b) Đường đi của OT-CFM: đoạn thẳng với vận tốc không
> đổi, nên 4 bước Euler nằm đúng trên đường đi và tới đúng $x_1$.

## 2.4. Matcha-TTS

Matcha-TTS [1] là mô hình âm học không tự hồi quy do Mehta et al. đề xuất năm 2024. Mô hình kết hợp bộ mã hóa văn bản và
cơ chế căn chỉnh của Glow-TTS [2], Grad-TTS [26] với một bộ giải mã huấn luyện bằng OT-CFM. Phần mô tả dưới đây theo bài
báo gốc và mã nguồn chính thức, phiên bản `bd4d90d`, cũng là điểm xuất phát của đề tài.

### 2.4.1. Kiến trúc tổng thể

Matcha-TTS gồm ba thành phần (Hình 2.5):

1. **Bộ mã hóa văn bản.** Ánh xạ chuỗi âm vị thành chuỗi vector $\mu_x$, mỗi âm vị một vector 80 chiều. Có thể hiểu
   $\mu_x$ là mel-spectrogram "trung bình" của từng âm vị.
2. **Bộ dự đoán độ dài.** Cho biết mỗi âm vị kéo dài bao nhiêu khung.
3. **Bộ giải mã flow matching.** Sinh mel-spectrogram chi tiết, với điều kiện là $\mu_x$ đã được kéo dãn theo độ dài.

Lúc huấn luyện, độ dài thật của từng âm vị được tìm bằng MAS. Lúc suy luận, độ dài lấy từ bộ dự đoán. Ba thành phần được
huấn luyện cùng lúc với tổng của ba hàm mất mát.

> **Hình 2.5.** Kiến trúc Matcha-TTS. *(Cần vẽ: chuỗi âm vị → bộ mã hóa văn bản (prenet, transformer) → $\mu_x$ và bộ dự
> đoán độ dài; nhánh huấn luyện: MAS giữa $\mu_x$ và mel thật → độ dài thật; kéo dãn $\mu_x$ → $\mu_y$ → bộ giải mã U-Net
> 1D nhận $x_t$, $\mu_y$, $t$, vector giọng → vận tốc. Vẽ theo Hình 1 của [1].)*

### 2.4.2. Bộ mã hóa văn bản

Bộ mã hóa văn bản xử lý chuỗi âm vị qua các bước sau:

1. **Embedding.** Mỗi ký hiệu IPA được ánh xạ thành một vector 192 chiều.
2. **Prenet.** Ba lớp tích chập (kích thước nhân 5), mỗi lớp kèm ReLU, LayerNorm và dropout 0,5, giúp mỗi âm vị thấy được
   các âm vị lân cận.
3. **Ghép vector giọng (khi nhiều giọng).** Vector giọng $s$ (64 chiều) được ghép vào vector của mọi âm vị, nâng số kênh lên
   256.
4. **Transformer.** Một bộ mã hóa transformer [41] gồm 6 lớp, mỗi lớp có 2 đầu chú ý và một mạng truyền thẳng bằng tích chập
   (768 kênh, nhân 3), dropout 0,1.
   - Thông tin vị trí được đưa vào bằng mã hóa vị trí xoay (RoPE) [42], áp dụng cho một nửa số kênh của mỗi đầu chú ý,
     thay cho mã hóa vị trí tương đối của Glow-TTS.
   - Các tác giả cho biết lựa chọn này giảm bộ nhớ so với Grad-TTS [1].
5. **Chiếu đầu ra.** Một lớp tích chập 1×1 chiếu đầu ra transformer thành $\mu_x \in \mathbb{R}^{80 \times T_x}$, với $T_x$
   là số ký hiệu đầu vào.

### 2.4.3. Căn chỉnh đơn điệu (MAS) và prior loss

Để huấn luyện mà không cần công cụ căn chỉnh bên ngoài, Matcha-TTS dùng thuật toán MAS của Glow-TTS [2]. Một căn chỉnh $A$
gán mỗi khung mel $j$ cho đúng một âm vị $A(j)$, thỏa ba điều kiện:

- **Đơn điệu:** $A(j) \le A(j+1) \le A(j) + 1$, tức là đọc theo đúng thứ tự, không quay lại, không nhảy cóc.
- **Đầy đủ:** mọi âm vị có ít nhất một khung.
- **Hai đầu khớp nhau:** khung đầu thuộc âm vị đầu, khung cuối thuộc âm vị cuối.

Coi mỗi âm vị $i$ là một phân bố chuẩn $\mathcal{N}(\mu_i, I)$ trên các khung mel. MAS tìm căn chỉnh có khả năng lớn nhất [2]:

$$A^* = \arg\max_A \sum_{j=1}^{T_y} \log \mathcal{N}\big(y_j;\, \mu_{A(j)},\, I\big).$$

Bài toán được giải bằng quy hoạch động [2]:

$$Q_{i,j} = \max\big(Q_{i-1,\,j-1},\; Q_{i,\,j-1}\big) + \log \mathcal{N}(y_j;\, \mu_i, I),$$

rồi lần ngược từ ô cuối để lấy đường đi tối ưu (Hình 2.6). Độ phức tạp là $O(T_x T_y)$, và bước này không truyền gradient.
Độ dài thật $d_i$ của âm vị $i$ là số khung được gán cho nó.

Sau khi có căn chỉnh, $\mu_x$ được kéo dãn thành $\mu_y \in \mathbb{R}^{80 \times T_y}$: khung $j$ nhận vector
$\mu_{A(j)}$. *Prior loss* [1], [26] kéo $\mu_y$ về gần mel thật:

$$\mathcal{L}_{\text{prior}} = \frac{1}{F\,T_y} \sum_{j=1}^{T_y} \sum_{k=1}^{F}
\frac{1}{2}\Big( \big(y_{k,j} - \mu_{k,A(j)}\big)^2 + \log 2\pi \Big), \qquad F = 80.$$

Hai bước bổ trợ nhau. $\mu_x$ càng gần mel thật thì MAS căn chỉnh càng chính xác, và căn chỉnh càng chính xác thì $\mu_x$
học càng tốt. Nhờ vậy mô hình tự học cách đọc và cách căn chỉnh cùng lúc.

Hình 2.6 là kết quả MAS thật trên ba âm tiết *khổ sở đã* (63 khung, khoảng 0,73 s). Cách đọc hình:

- **Trục dọc** là 33 ký hiệu đầu vào, xếp từ dưới lên. Đó là các ký tự IPA do eSpeak NG cho ra (*x ˈ o 4* cho *khổ*,
  *s ˈ ə ː 4* cho *sở*, *ɗ ˌ a ː 5* cho *đã*), khoảng trắng giữa hai âm tiết (␣) và ký hiệu trống (·) chèn giữa mọi cặp.
  Chữ số cuối mỗi âm tiết là dấu thanh (4 là thanh hỏi, 5 là thanh ngã); ˈ và ˌ là dấu trọng âm do eSpeak NG thêm vào.
- **Mỗi cột có đúng một ô đen**: mỗi khung mel thuộc về đúng một ký hiệu. Đi từ trái sang phải, ô đen hoặc ở lại hàng cũ
  hoặc lên đúng một hàng, nên các ô đen tạo thành một bậc thang từ góc dưới bên trái lên góc trên bên phải. Đó là điều kiện
  đơn điệu: đọc đúng thứ tự, không quay lại, không bỏ qua ký hiệu nào.
- **Chiều dài mỗi bậc** là số khung $d_i$ gán cho ký hiệu đó, cũng là độ dài mà bộ dự đoán độ dài học theo (mục 2.4.4).
  Phần lớn ký hiệu chỉ nhận 1–3 khung; bậc dài nhất (9 khung, khoảng 0,1 s) nằm giữa nguyên âm của *đã*.

MAS chỉ buộc đúng thứ tự, không buộc mỗi khung rơi vào đúng ký tự IPA mà tai nghe thấy. Trong hình, bậc 9 khung nói trên
thuộc ký hiệu trống ngay sau *a*, còn chính *a* chỉ nhận 1 khung. Tương tự, đoạn khung 595–602, nằm giữa hai vạch trắng của
*khổ* và *sở*, có năng lượng rất thấp (chỗ chuyển sang phụ âm *s*); MAS gán đoạn này chủ yếu cho khoảng trắng và các ký hiệu
trống, còn chính ký tự *s* chỉ nhận 1 khung. Vì vậy không nên đọc độ dài của từng ký tự IPA như độ dài của âm đó. Khi cần
ranh giới có nghĩa, đề tài lấy cả khối khung từ ký tự đầu đến ký tự cuối của mỗi âm tiết, bỏ các khung gần như lặng ở hai
đầu. Vạch trắng ở hình trên và ranh giới âm tiết ở Hình 2.2, 2.3 được tính theo cách này.

![Hình 2.6](hinh/chuong_2/hinh_2_6.png)

> **Hình 2.6.** Căn chỉnh MAS của ba âm tiết "khổ sở đã" (lấy từ đoạn ở Hình 2.2), giọng Hồng Nhung, tính bằng mô hình đã
> huấn luyện của đề tài.
> Trên: mel-spectrogram, vạch trắng là ranh giới âm tiết. Dưới: ma trận căn chỉnh giữa ký hiệu đầu vào (trục dọc, gồm ký
> tự IPA và ký hiệu trống chèn giữa, mục 2.2.4) và khung mel (trục ngang); ô đen là khung được gán cho ký hiệu đó. Từ một
> khung sang khung kế tiếp, đường đi giữ nguyên ký hiệu hoặc lên đúng một ký hiệu, đúng điều kiện đơn điệu.

### 2.4.4. Bộ dự đoán độ dài

Bộ dự đoán độ dài gồm:

- hai lớp tích chập (256 kênh, nhân 3), mỗi lớp kèm ReLU, LayerNorm và dropout 0,1;
- một lớp chiếu cho ra $\log \hat{w}_i$, tức log độ dài dự đoán của từng âm vị.

Đầu vào là trạng thái ẩn của bộ mã hóa văn bản (đã chứa vector giọng), nhưng gradient bị chặn ở đây. Nhờ vậy hàm mất mát
độ dài không làm xáo trộn việc học của bộ mã hóa. Bộ dự đoán được huấn luyện bằng sai số bình phương trên log độ dài, như
Glow-TTS [2] và Matcha-TTS [1]:

$$\mathcal{L}_{\text{dur}} = \frac{1}{\sum T_x} \sum_i \big(\log \hat{w}_i - \log d_i\big)^2,$$

trong đó tổng ở mẫu số lấy trên mọi câu trong batch. Đây là bộ dự đoán **tất định**: cùng văn bản và cùng giọng thì luôn cho
cùng một chuỗi độ dài. Khi suy luận, theo mã nguồn Matcha-TTS [1], độ dài mỗi âm vị là

$$\hat{d}_i = \big\lceil \exp(\log \hat{w}_i) \big\rceil \cdot \alpha,$$

với $\alpha$ là hệ số tốc độ (`length_scale`; $\alpha > 1$ đọc chậm hơn). Hệ số này nhân đều cho mọi âm vị, kể cả chỗ ngừng.
Mục 2.7 phân tích hệ quả của cách mô hình hóa này đối với nhịp đọc.

### 2.4.5. Bộ giải mã

Bộ giải mã là mạng ước lượng trường vận tốc $v_\theta(x_t, \mu_y, s, t)$ của OT-CFM (mục 2.3.5). Mạng được xây dựng như
sau:

- **Đầu vào.** Ba chuỗi được ghép theo chiều kênh: mel đang sinh $x_t$ (80 kênh), $\mu_y$ (80 kênh) và vector giọng $s$
  lặp lại theo thời gian (64 kênh), tổng cộng 224 kênh.
- **Thời điểm $t$.** $t$ được mã hóa bằng hàm sin, rồi qua một mạng hai lớp thành vector 1 024 chiều. Vector này được cộng
  vào mọi khối dư.
- **Thân mạng.** Một U-Net 1D [43] gồm hai mức đi xuống (256 kênh), hai khối giữa và hai mức đi lên có kết nối tắt.
  - Mỗi mức gồm một khối tích chập dư (GroupNorm, Mish) và một khối transformer (2 đầu chú ý, mỗi đầu 64 chiều).
  - Mạng truyền thẳng của khối transformer dùng hàm kích hoạt snake-beta lấy từ BigVGAN [44].
  - Các khối transformer của bộ giải mã không dùng mã hóa vị trí.
  - Nhánh đi xuống giảm chiều thời gian một nửa. Mã nguồn đệm độ dài mel cho chia hết cho 4 để kích thước khớp khi đi
    lên và nối với kết nối tắt.
- **Đầu ra.** Một lớp tích chập 1×1 cho ra vận tốc 80 chiều.

So với Grad-TTS, có hai khác biệt chính:

- Bộ giải mã dùng tích chập 1D thay cho 2D, nên tốn ít bộ nhớ hơn.
- Nhiễu xuất phát $x_0 \sim \mathcal{N}(0, I)$ không lấy $\mu$ làm trung bình [1].

Hàm mất mát của bộ giải mã là OT-CFM tính trên các khung hợp lệ, với $x_1$ là mel thật đã chuẩn hóa [1]:

$$\mathcal{L}_{\text{CFM}} = \mathbb{E}_{t, x_0}\, \frac{1}{F\,T_y} \sum_{j=1}^{T_y}
\Big\| v_\theta\big(\psi_t(x_0), \mu_y, s, t\big)_j - \big(x_{1,j} - (1 - \sigma_{\min})\, x_{0,j}\big) \Big\|^2.$$

Cần lưu ý cách thông tin giọng đi vào mô hình. Vector giọng được ghép vào bộ mã hóa văn bản, nên ảnh hưởng đến $\mu_x$ và
độ dài. Ở bộ giải mã, vector giọng chỉ được ghép một lần ở đầu vào: bên trong U-Net, các khối sau chỉ nhận thông tin giọng
gián tiếp qua đầu ra của khối trước (chương 3, sửa đổi A).

### 2.4.6. Hàm mất mát và huấn luyện

Hàm mất mát tổng là tổng ba thành phần với trọng số bằng nhau [1]:

$$\mathcal{L} = \mathcal{L}_{\text{dur}} + \mathcal{L}_{\text{prior}} + \mathcal{L}_{\text{CFM}}.$$

Trong bài báo gốc, mô hình được huấn luyện trên LJSpeech (một người đọc tiếng Anh, khoảng 24 giờ) với 500 000 bước cập
nhật trên 2 GPU, batch 32, tốc độ học $10^{-4}$ [1]. Bảng 2.4 tóm tắt các siêu tham số chính theo mã nguồn.

**Bảng 2.4.** Siêu tham số chính của Matcha-TTS (mã nguồn chính thức, commit `bd4d90d`)

| Thành phần | Siêu tham số |
|---|---|
| Embedding âm vị | 192 chiều; có ký hiệu trống chèn giữa các âm vị |
| Prenet | 3 lớp tích chập, nhân 5, dropout 0,5 |
| Transformer mã hóa | 6 lớp, 2 đầu chú ý, mạng truyền thẳng 768 kênh (nhân 3), dropout 0,1, RoPE |
| Bộ dự đoán độ dài | 2 lớp tích chập 256 kênh, nhân 3, dropout 0,1; sai số bình phương trên log độ dài |
| Vector giọng | 64 chiều, bảng tra theo ID (khi có nhiều giọng) |
| Bộ giải mã | U-Net 1D, kênh (256, 256), 2 khối giữa, mỗi mức 1 khối transformer (2 đầu × 64), dropout 0,05, snake-beta |
| OT-CFM | $\sigma_{\min} = 10^{-4}$; giải ODE bằng Euler |
| Tối ưu | Adam, tốc độ học $10^{-4}$, batch 32 |

### 2.4.7. Suy luận

Quá trình sinh một câu gồm năm bước:

1. Bộ mã hóa văn bản tính $\mu_x$ và $\log \hat{w}$ từ chuỗi âm vị và vector giọng.
2. Tính độ dài từng âm vị $\hat{d}_i = \lceil \exp(\log \hat{w}_i) \rceil \cdot \alpha$, suy ra tổng số khung
   $T_y = \sum_i \hat{d}_i$.
3. Kéo dãn $\mu_x$ thành $\mu_y$ theo các độ dài này.
4. Lấy nhiễu $x_0 \sim \mathcal{N}(0, \tau^2 I)$, giải ODE bằng $N$ bước Euler để được mel-spectrogram.
5. Bỏ chuẩn hóa mel, rồi đưa qua vocoder để được sóng âm.

Như vậy người dùng có ba tham số điều chỉnh:

- số bước $N$;
- temperature $\tau$ (bài báo dùng 0,667);
- hệ số tốc độ $\alpha$.

Tốc độ sinh được đo bằng hệ số thời gian thực (RTF), tức thời gian sinh chia cho độ dài âm thanh sinh ra (mục 2.9.7).

### 2.4.8. Kết quả của bài báo gốc

Bảng 2.5 trích kết quả của Matcha-TTS trên LJSpeech, so với các mô hình khác trong cùng bài [1]. Ký hiệu MAT-$N$ và
GRAD-$N$ chỉ Matcha-TTS và Grad-TTS sinh với $N$ bước.

**Bảng 2.5.** Kết quả trên LJSpeech, trích từ Bảng 1 của [1]. WER đo bằng Whisper medium; MOS có khoảng tin cậy 95 %
khoảng ±0,08.

| Hệ thống | Tham số | Bộ nhớ huấn luyện (GiB) | RTF | WER (%) | MOS |
|---|---|---|---|---|---|
| MAT-10 | 18,2 M | 4,8 | 0,038 | 2,09 | 3,84 |
| MAT-4 | 18,2 M | 4,8 | 0,019 | 2,15 | 3,77 |
| MAT-2 | 18,2 M | 4,8 | 0,015 | 2,34 | 3,65 |
| GRAD-10 | 14,8 M | 7,8 | 0,049 | 3,44 | 3,49 |
| FastSpeech 2 | 41,2 M | 6,0 | 0,010 | 4,18 | 3,29 |
| VITS | 36,3 M | 12,4 | 0,074 | 2,52 | 3,71 |
| Mel thật qua vocoder | – | – | – | – | 4,13 |

Theo bài báo, Matcha-TTS đạt MOS cao nhất trong các hệ thống TTS được so sánh, tốn ít bộ nhớ huấn luyện nhất, và dễ hiểu
nhất ngay cả khi chỉ dùng hai bước sinh. Phần kết luận của bài nêu ba hướng phát triển: làm mô hình nhiều giọng, mô hình hóa
độ dài theo xác suất, và áp dụng cho dữ liệu khó, đa dạng như lời nói tự nhiên [1].

### 2.4.9. Những điểm Matcha-TTS gốc còn để ngỏ

Xét theo yêu cầu của đề tài, Matcha-TTS gốc còn ba điểm cần mở rộng. Mỗi điểm ứng với một sửa đổi ở chương 3.

1. **Giọng chỉ nhận qua ID.** Các thí nghiệm gốc chỉ có một người đọc. Mã nguồn hỗ trợ nhiều giọng qua bảng embedding theo
   ID, nên chỉ đọc được các giọng đã học và không có chế độ zero-shot. Vector giọng chỉ vào bộ giải mã một lần ở đầu vào,
   trong khi nghiên cứu gần đây cho thấy thông tin giọng phân bố không đều qua các lớp và các bước sinh [18]. Xem chương 3:
   mô hình lai và sửa đổi A.
2. **Độ dài tất định.** Bộ dự đoán độ dài cho một giá trị duy nhất, học bằng sai số bình phương trên log. Hệ quả là lời nói
   bị rút ngắn một cách có hệ thống (mục 2.7.1). Xem chương 3, sửa đổi C.
3. **Chỉ có temperature để điều chỉnh khi sinh.** Mô hình không được huấn luyện với điều kiện bị bỏ ngẫu nhiên, nên không
   áp dụng được classifier-free guidance (mục 2.7.3). Xem chương 3, sửa đổi B.

Hai trong ba điểm này, nhiều giọng và độ dài xác suất, chính là các hướng mà tác giả Matcha-TTS đã nêu.

## 2.5. Vocoder HiFi-GAN

### 2.5.1. Mạng đối sinh

Mạng đối sinh (GAN) [45] gồm hai mạng huấn luyện đối kháng nhau:

- **Bộ sinh** $G$ cố gắng tạo ra mẫu giống thật.
- **Bộ phân biệt** $D$ cố gắng phân biệt mẫu thật với mẫu do $G$ sinh ra.

HiFi-GAN [4] dùng dạng bình phương tối thiểu của GAN (LSGAN) [46]. Gọi $x$ là sóng âm thật và $s$ là mel-spectrogram tương
ứng:

$$\mathcal{L}_{\text{adv}}(D) = \mathbb{E}\Big[\big(D(x) - 1\big)^2 + D\big(G(s)\big)^2\Big], \qquad
\mathcal{L}_{\text{adv}}(G) = \mathbb{E}\Big[\big(D(G(s)) - 1\big)^2\Big].$$

HiFi-GAN sinh âm thanh chất lượng cao và nhanh, nên được dùng phổ biến làm vocoder cho các mô hình âm học sinh
mel-spectrogram, trong đó có Matcha-TTS và P-Flow.

### 2.5.2. Bộ sinh

Bộ sinh của HiFi-GAN là một mạng tích chập hoàn toàn:

- **Tăng độ phân giải thời gian.** Mel-spectrogram đi qua các lớp tích chập chuyển vị, nâng độ phân giải thời gian từ khung
  lên mẫu. Ở bản V1 có bốn lớp, với hệ số 8, 8, 2, 2, tổng cộng 256 lần, đúng bằng bước nhảy của mel-spectrogram.
- **Khối MRF sau mỗi lớp.** Mỗi lớp tích chập chuyển vị được theo sau bởi một khối hợp nhất trường tiếp nhận (MRF). Khối này
  cộng đầu ra của ba khối dư có kích thước nhân 3, 7, 11 và các mức giãn (dilation) khác nhau. Nhờ vậy mạng nhìn được đồng
  thời các mẫu hình ngắn và dài trong tín hiệu.

Bản V1 có 512 kênh ẩn và 13,92 triệu tham số [4].

### 2.5.3. Bộ phân biệt

HiFi-GAN dùng hai nhóm bộ phân biệt:

- **Bộ phân biệt đa chu kỳ (MPD).** Gồm năm bộ phân biệt con với chu kỳ $p$ = 2, 3, 5, 7, 11. Các chu kỳ được chọn là số
  nguyên tố để ít trùng lặp nhất có thể [4]. Mỗi bộ con xếp sóng âm 1D độ dài $T$ thành ma trận $T/p \times p$, rồi dùng
  tích chập 2D có chiều rộng 1 theo trục chu kỳ. Nhờ vậy bộ con nhìn thấy các mẫu cách nhau đúng $p$ bước. Tiếng nói hữu
  thanh có tính tuần hoàn, nên MPD giúp bộ sinh tạo đúng cấu trúc chu kỳ của sóng âm.
- **Bộ phân biệt đa thang (MSD).** Lấy từ MelGAN [47]. Gồm ba bộ con làm việc trên sóng âm gốc và trên sóng âm đã lấy trung
  bình gộp với hệ số 2 và 4, giúp nắm cấu trúc liên tục và dài hạn của tín hiệu.

### 2.5.4. Hàm mất mát

Ngoài hàm mất mát đối kháng, bộ sinh còn được huấn luyện với hai hàm mất mát phụ [4]:

$$\mathcal{L}_G = \mathcal{L}_{\text{adv}}(G) + \lambda_{\text{fm}}\,\mathcal{L}_{\text{fm}} + \lambda_{\text{mel}}\,\mathcal{L}_{\text{mel}},
\qquad \lambda_{\text{fm}} = 2,\; \lambda_{\text{mel}} = 45.$$

- **$\mathcal{L}_{\text{mel}}$** là khoảng cách L1 giữa mel-spectrogram của sóng âm sinh ra và của sóng âm thật. Hàm này giúp
  huấn luyện ổn định và tập trung vào những gì tai nghe được.
- **$\mathcal{L}_{\text{fm}}$** (feature matching) là khoảng cách L1 giữa đặc trưng ở từng lớp của bộ phân biệt khi nhận
  sóng âm thật và sóng âm sinh ra, chuẩn hóa theo số đặc trưng của lớp.

Các thành phần đối kháng và feature matching được cộng trên mọi bộ phân biệt con.

### 2.5.5. Chất lượng và vấn đề lệch đầu vào

Trên LJSpeech, HiFi-GAN V1 đạt MOS 4,36, so với 4,45 của audio thật. Bản V1 sinh nhanh gấp khoảng 1,43 lần thời gian thực
trên CPU và khoảng 168 lần trên GPU [4].

Tuy vậy, vocoder được huấn luyện trên mel-spectrogram tính từ audio thật. Mel do mô hình âm học sinh ra luôn khác mel thật
một chút: mượt hơn, lệch nhẹ về phổ. Vocoder gặp đầu vào lạ nên có thể sinh ra tạp âm.

Cách khắc phục là tinh chỉnh vocoder trên chính mel do mô hình âm học sinh ra, ghép với sóng âm thật tương ứng. Hai chuỗi
này phải khớp nhau từng khung:

- Với Tacotron 2, mel được sinh ở chế độ teacher forcing.
- Với mô hình dùng độ dài tường minh như Matcha-TTS, mel được sinh với độ dài lấy từ căn chỉnh của audio thật thay cho độ
  dài dự đoán. Mel này được gọi là mel căn theo audio thật (ground-truth aligned, GTA).

Trong thí nghiệm của bài báo HiFi-GAN, hệ thống Tacotron 2 kết hợp HiFi-GAN V1 có MOS tăng từ 3,91 lên 4,18 sau khi tinh
chỉnh vocoder 100 000 bước, gần với 4,23 của audio thật [4]. Mã nguồn HiFi-GAN có phát hành một bản "universal" huấn luyện
sẵn trên dữ liệu nhiều người nói; đây là điểm xuất phát của việc tinh chỉnh vocoder trong đề tài (chương 3).

## 2.6. Tổng hợp tiếng nói nhiều giọng và zero-shot

Một hệ thống TTS nhiều giọng phải trả lời hai câu hỏi:

- Thông tin về giọng được biểu diễn thế nào?
- Mô hình có đọc được giọng không có trong dữ liệu huấn luyện hay không?

Có ba cách tiếp cận chính, trình bày dưới đây theo mức độ linh hoạt tăng dần.

### 2.6.1. Bảng embedding theo ID

Mỗi người nói $i$ trong dữ liệu huấn luyện có một vector $e_i \in \mathbb{R}^d$, nằm trong một bảng tra và được học cùng với
mô hình. Matcha-TTS dùng $d = 64$ (mục 2.4.2).

Ưu điểm:

- Vector $e_i$ được học từ toàn bộ dữ liệu của người đó, thường vài giờ.
- Vector đi vào cả bộ mã hóa, bộ dự đoán độ dài và bộ giải mã. Vì vậy nó mang cả âm sắc lẫn thói quen đọc của người đó:
  tốc độ, cách ngừng, âm vực.
- Giọng ổn định giữa các câu.

Nhược điểm:

- Chỉ đọc được các giọng đã học.
- Muốn thêm giọng mới phải tinh chỉnh mô hình với dữ liệu của giọng đó, ít nhất vài chục phút.
- Kích thước bảng cố định từ đầu, nên phải để dư sẵn các hàng.

### 2.6.2. Bộ mã hóa người nói

Các mạng xác minh người nói như x-vector [48] và ECAPA-TDNN [8] được huấn luyện để phân biệt người nói. Chúng cho ra một
vector cố định từ một đoạn ghi âm bất kỳ. Dùng vector này làm điều kiện cho TTS thì mô hình đọc được cả giọng chưa gặp.
Đây là cách làm của SV2TTS [49] và YourTTS [50].

Hạn chế của cách này là toàn bộ thông tin về giọng bị nén vào một vector cố định. Vector này lại được học cho bài toán phân
biệt người nói, không phải cho bài toán tái tạo giọng. Thí nghiệm của P-Flow minh họa rõ hạn chế này [16]. Khi chỉ thay cách
nhận giọng, giữ nguyên dữ liệu và phần còn lại của mô hình:

- dùng vector cố định cho độ giống giọng (SECS) 0,373;
- đưa trực tiếp audio mẫu vào bộ mã hóa văn bản cho SECS 0,544.

### 2.6.3. Học từ audio mẫu

Hướng thứ ba để mô hình đọc trực tiếp một đoạn ghi âm ngắn của người nói, gọi là **audio mẫu** (speech prompt), như một phần
của chuỗi đầu vào. Mô hình tự dùng cơ chế chú ý để lấy thông tin giọng từ audio mẫu. Cách này được gọi là học trong ngữ
cảnh, vì mô hình không cần học trước người nói đó. Bốn mô hình tiêu biểu được tóm tắt dưới đây.

**VALL-E** [17] coi TTS là bài toán mô hình ngôn ngữ trên mã âm thanh.

- **Mã hóa âm thanh:** dùng codec nơ-ron EnCodec [51], với 8 tầng lượng tử hóa, 75 khung mỗi giây.
- **Sinh mã:** một mô hình tự hồi quy sinh mã của tầng thứ nhất; một mô hình không tự hồi quy sinh mã của 7 tầng còn lại.
- **Dữ liệu:** 60 000 giờ tiếng Anh của LibriLight [52], hơn 7 000 người nói.
- **Kết quả:** sinh được giọng mới từ 3 giây audio mẫu. Độ giống giọng đo bằng WavLM-TDNN đạt 0,580 trên LibriSpeech
  test-clean.

**XTTS** [15] gồm ba phần:

- một VQ-VAE (13 triệu tham số) mã hóa mel thành mã rời rạc, 21,53 khung mỗi giây;
- một mô hình GPT-2 [53] (443 triệu tham số) sinh tuần tự các mã đó từ văn bản. Audio mẫu được tóm thành 32 vector qua một
  bộ mã hóa điều kiện kiểu Perceiver;
- một bộ giải mã dựa trên HiFi-GAN (26 triệu tham số) sinh sóng âm.

XTTS hỗ trợ 16 ngôn ngữ (không có tiếng Việt), huấn luyện trên tổng cộng 27 281,6 giờ.

**F5-TTS** [13] tiếp nối hướng của Voicebox [54]: mô hình được huấn luyện để điền phần mel-spectrogram bị che, dựa vào văn
bản và phần mel còn lại.

- **Kiến trúc:** Diffusion Transformer (DiT) [55] với 22 lớp. Văn bản được tinh chỉnh qua các khối ConvNeXt V2 [56]. Tổng
  cộng 335,8 triệu tham số.
- **Văn bản và độ dài:** văn bản ở mức ký tự được đệm bằng ký hiệu lấp đầy cho bằng số khung mel. Không có bộ dự đoán độ dài
  hay căn chỉnh âm vị. Tổng độ dài câu sinh được ước lượng theo tỉ lệ số ký tự so với audio mẫu.
- **Dữ liệu:** khoảng 95 000 giờ tiếng Anh và tiếng Trung của bộ Emilia [57].
- **Kết quả:** RTF 0,15 với 16 bước sinh trên GPU RTX 3090.
- **Yêu cầu khi sinh:** cần văn bản của audio mẫu.

**P-Flow** [16] là mô hình gần nhất với đề tài, cũng là mô hình dùng flow matching và mel-spectrogram như Matcha-TTS.

- **Bộ mã hóa văn bản nhận audio mẫu.** Audio mẫu (mel 3 giây, 259 khung) và embedding âm vị được chiếu về cùng số chiều, đi
  qua cùng một prenet, rồi được cộng mã hóa vị trí và một embedding phân biệt "phần audio mẫu" với "phần văn bản". Hai phần
  được nối thành một chuỗi đưa vào transformer, nên mỗi âm vị chú ý được tới audio mẫu. Chỉ phần đầu ra ứng với văn bản được
  giữ lại, kéo dãn theo độ dài rồi đưa vào bộ giải mã (Hình 2.7).
- **Cách lấy audio mẫu khi huấn luyện.** Audio mẫu là một đoạn 3 giây cắt ngẫu nhiên trong chính câu đang học. Để mô hình
  không chỉ chép lại đoạn này, đoạn audio mẫu bị loại khỏi hàm mất mát của bộ mã hóa và bộ giải mã.
- **Bộ dự đoán độ dài.** Giống Glow-TTS: tất định, học bằng sai số bình phương trên log độ dài, đầu vào là trạng thái ẩn đã
  mang thông tin giọng, gradient bị chặn.
- **Bộ giải mã.** Flow matching dạng WaveNet [58], 18 lớp, 512 kênh.
- **Khi sinh.** Audio mẫu lấy từ một câu khác của người cần bắt chước. Không cần văn bản của audio mẫu. Mặc định sinh 10 bước
  Euler, có guidance (mục 2.7.3).
- **Dữ liệu.** Phần câu dài hơn 3 giây của tập huấn luyện LibriTTS [59]: 256 giờ, trên tổng số 580 giờ của 2 456 người nói.
- **Kết quả.** Trên LibriSpeech test-clean:
  - WER 2,6 % và SECS 0,544, trong khi VALL-E (60 000 giờ) có WER 5,9 % và SECS 0,580;
  - mốc trần là audio thật tái tổng hợp qua HiFi-GAN, SECS 0,64;
  - thời gian sinh 0,115 s so với khoảng 2,5 s của VALL-E;
  - bộ mã hóa văn bản chỉ có 3,37 triệu tham số.

Chính các tác giả P-Flow cũng nêu một giới hạn: khả năng zero-shot của bộ dự đoán độ dài vẫn còn hạn chế và để lại cho nghiên
cứu sau [16]. Nói cách khác, âm sắc đi theo audio mẫu, nhưng nhịp đọc thì chưa.

> **Hình 2.7.** Bộ mã hóa văn bản nhận audio mẫu của P-Flow. *(Cần vẽ: mel audio mẫu 3 s và embedding âm vị → chiếu cùng số
> chiều → prenet chung → cộng mã hóa vị trí và embedding đoạn → nối chuỗi → transformer → chỉ giữ phần văn bản → kéo dãn
> theo độ dài → bộ giải mã. Tham khảo Hình 1 của [16].)*

### 2.6.4. So sánh và định hướng

Bảng 2.6 so sánh các mô hình trên theo những tiêu chí quan trọng với đề tài.

**Bảng 2.6.** So sánh các mô hình TTS nhiều giọng và zero-shot. Số liệu lấy từ bài báo gốc của từng mô hình.

| Mô hình | Cách sinh | Biểu diễn âm thanh | Nhận giọng | Độ dài | Cần văn bản của audio mẫu | Tham số | Dữ liệu huấn luyện |
|---|---|---|---|---|---|---|---|
| VALL-E [17] | Tự hồi quy, rồi không tự hồi quy | Mã EnCodec, 75 Hz | Audio mẫu 3 s | Ngầm | Có | – | 60 000 h, tiếng Anh |
| XTTS [15] | Tự hồi quy (GPT-2) | Mã VQ-VAE, 21,53 Hz | Audio mẫu, tóm thành 32 vector | Ngầm | Không | ≈ 482 M (ba phần chính) | 27 282 h, 16 ngôn ngữ |
| F5-TTS [13] | Không tự hồi quy, flow matching | Mel | Audio mẫu, điền phần bị che | Chỉ tổng độ dài | Có | 336 M | ≈ 95 000 h, Anh, Trung |
| P-Flow [16] | Không tự hồi quy, flow matching | Mel 80 dải | Audio mẫu 3 s trong bộ mã hóa văn bản | Từng âm vị, tất định | Không | Bộ mã hóa 3,4 M | 256 h, tiếng Anh |
| Matcha-TTS [1] | Không tự hồi quy, flow matching | Mel 80 dải | ID | Từng âm vị, tất định | – | 18,2 M | 24 h, một người đọc |

Từ bảng có thể rút ra bốn nhận xét.

1. **Quy mô.** VALL-E, XTTS và F5-TTS dùng hàng vạn giờ dữ liệu và hàng trăm triệu tham số. P-Flow cho thấy cách đưa audio
   mẫu vào bộ mã hóa văn bản hoạt động tốt với vài trăm giờ. PhoAudiobook có khoảng 940 giờ huấn luyện (mục 2.8.1), cùng cỡ
   với P-Flow, nên hướng này khả thi cho tiếng Việt.
2. **Độ dài.** Ở mô hình tự hồi quy, độ dài là ngầm và có thể sinh thừa: các mô hình dựa trên XTTS-v2 có 37,81 % lỗi từ
   trên câu ngắn tiếng Việt [11]. F5-TTS chỉ biết tổng độ dài, ước theo số ký tự. P-Flow và Matcha-TTS quyết định độ dài từng âm vị một cách
   tường minh, nên phù hợp với yêu cầu đo và điều khiển nhịp, khoảng ngừng của đề tài.
3. **P-Flow và Matcha-TTS có chung nhiều thành phần:**
   - cùng mel-spectrogram 80 dải ở 22 050 Hz;
   - cùng kiểu bộ mã hóa văn bản (prenet, transformer 6 lớp, 2 đầu chú ý, 192 chiều);
   - cùng MAS và bộ dự đoán độ dài tất định;
   - cùng bộ giải mã flow matching.

   Vì vậy có thể thêm nhánh audio mẫu của P-Flow vào Matcha-TTS mà không phải đổi bộ giải mã hay vocoder.
4. **ID và audio mẫu bổ sung cho nhau.**
   - ID mang cách đọc học từ hàng giờ dữ liệu và cho giọng ổn định, nhưng chỉ dùng được cho giọng đã học.
   - Audio mẫu cho phép đọc giọng bất kỳ từ 3 giây, nhưng mô hình chỉ biết những gì có trong 3 giây đó, và nhịp đọc chưa đi
     theo audio mẫu.

   Đây là cơ sở để đề tài xây dựng một mô hình nhận cả hai đường trên cùng một bộ trọng số (chương 3).

## 2.7. Mô hình hóa độ dài và classifier-free guidance

### 2.7.1. Vì sao bộ dự đoán độ dài tất định làm lời nói ngắn đi

Mục này là phân tích của đề tài, dựa trên hai kết quả toán học có sẵn được trích dẫn bên dưới.

Cùng một văn bản, cùng một người đọc, độ dài của mỗi âm vị vẫn thay đổi giữa các lần đọc. Có thể coi độ dài $d$ của một âm
vị là một biến ngẫu nhiên với phân bố $p(d \mid c)$. Bộ dự đoán tất định học bằng sai số bình phương trên $\log d$, nên
nghiệm tối ưu của nó là trung bình có điều kiện của log độ dài [82]:

$$\log \hat{w} = \mathbb{E}[\log d \mid c] \quad\Longrightarrow\quad \hat{w} = \exp\big(\mathbb{E}[\log d \mid c]\big),$$

tức trung bình nhân của độ dài. Vì hàm mũ là hàm lồi, bất đẳng thức Jensen [83] cho

$$\exp\big(\mathbb{E}[\log d]\big) \;\le\; \mathbb{E}\big[\exp(\log d)\big] = \mathbb{E}[d],$$

và dấu bằng chỉ xảy ra khi $d$ không đổi. Như vậy độ dài dự đoán **luôn không lớn hơn** độ dài trung bình thật, và độ hụt
càng lớn khi độ dài càng biến thiên.

Ví dụ, nếu $\log d$ có phân bố chuẩn với độ lệch chuẩn $\sigma$, tức $d$ có phân bố log-chuẩn, thì
$\mathbb{E}[d] = e^{m + \sigma^2/2}$ [84] trong khi
$\hat{w} = e^{m}$ (cũng là trung vị). Tỉ lệ giữa độ dài dự đoán và độ dài trung bình thật là $e^{-\sigma^2/2}$ (Bảng 2.7).

**Bảng 2.7.** Tỉ lệ độ dài dự đoán so với độ dài trung bình thật, khi $\log d$ có phân bố chuẩn

| Độ lệch chuẩn $\sigma$ của $\log d$ | 0,2 | 0,5 | 0,8 | 1,0 |
|---|---|---|---|---|
| Tỉ lệ $e^{-\sigma^2/2}$ | 0,98 | 0,88 | 0,73 | 0,61 |

Từ đây suy ra mấy hệ quả cụ thể:

- **Âm vị thường bị rút ngắn ít.** Các âm vị trong lời đọc liền mạch có độ dài khá ổn định ($\sigma$ nhỏ), nên chỉ ngắn đi
  một chút.
- **Khoảng ngừng bị rút ngắn mạnh.** Khoảng ngừng ở dấu câu và âm tiết cuối cụm biến thiên rất lớn: cùng một dấu phẩy, có lúc
  người đọc không ngừng, có lúc ngừng gần một giây. Phân bố này lại thường có hai đỉnh (ngừng hoặc không ngừng). Giá trị
  hồi quy rơi vào khoảng giữa, nên mô hình cho nhiều khoảng ngừng ngắn thay cho vài khoảng ngừng dài. Lời đọc vì vậy dồn dập
  và đều đều.
- **Phép làm tròn lên chỉ bù được một phần.** Phép $\lceil\cdot\rceil$ khi suy luận cộng thêm tối đa một khung cho mỗi âm vị,
  không xóa được độ hụt ở những âm vị dài.
- **Hệ số tốc độ $\alpha$ không sửa được tỉ lệ giữa tiếng nói và khoảng ngừng**, vì nó nhân đều cho mọi âm vị. Kéo dài câu
  cho đủ tổng độ dài thì các âm tiết lại chậm hơn thật.

Điểm quan trọng là độ hụt này đến từ chính hàm mất mát, không phải do mô hình học chưa đủ. Từ đó có thể đưa ra một dự đoán
kiểm chứng được: tỉ lệ độ dài câu sinh so với câu thật sẽ gần như không đổi trong suốt quá trình huấn luyện (chương 4).

Mehta et al. [5] so sánh bộ dự đoán độ dài tất định với bộ dự đoán độ dài xác suất dựa trên OT-CFM. Thí nghiệm gồm:

- **ba kiến trúc:** FastSpeech 2, Matcha-TTS và VITS;
- **bốn bộ dữ liệu:** hai bộ lời đọc (LJ Speech, RyanSpeech) và hai bộ lời nói tự nhiên.

Kết luận của bài là mô hình độ dài xác suất cải thiện các mô hình TTS không tự hồi quy dạng xác suất, nhất là với lời nói tự
nhiên. Ngược lại, mô hình dạng hồi quy như FastSpeech 2 không được lợi. Trên LJ Speech, loại lời đọc đều đặn nhất, lợi ích ít
rõ nhất. Đọc sách nói, với khoảng ngừng dài và đa dạng, nằm giữa lời đọc tin đều đặn và lời nói tự nhiên. Vì vậy lợi ích của
mô hình độ dài xác suất với dữ liệu của đề tài cần được đo trực tiếp.

### 2.7.2. Bộ dự đoán độ dài xác suất

Thay vì dự đoán một giá trị, bộ dự đoán độ dài xác suất học cả phân bố $p(d \mid h)$, với $h$ là trạng thái ẩn của bộ mã
hóa văn bản. Một cách làm là dùng một mô hình flow matching nhỏ trên chuỗi log độ dài [5]. Khi sinh, mô hình lấy nhiễu rồi
giải ODE để được một chuỗi độ dài. Mỗi lần lấy mẫu cho một nhịp đọc hợp lý khác nhau. VITS [9] cũng có một bộ dự đoán độ dài
ngẫu nhiên, dựa trên flow chuẩn hóa.

Khi suy luận có hai lựa chọn chính:

- **Lấy một mẫu ngẫu nhiên:** nhịp đọc đa dạng, nhưng có thể có câu nhịp lạ.
- **Lấy trung bình nhiều mẫu.** Nếu lấy trung bình theo log độ dài, kết quả lại là trung bình nhân và độ hụt Jensen quay trở
  lại. Nếu lấy trung bình theo độ dài thường (số khung hoặc giây), kết quả ước lượng $\mathbb{E}[d]$: hết độ hụt có hệ thống,
  nhưng mất tính đa dạng.

Lựa chọn của đề tài được trình bày ở chương 3.

### 2.7.3. Classifier-free guidance

Classifier-free guidance (CFG) [19] giúp mô hình sinh bám sát điều kiện hơn mà không cần một bộ phân loại riêng.

- **Khi huấn luyện:** điều kiện $c$ bị thay ngẫu nhiên bằng một điều kiện rỗng $\varnothing$ với một xác suất nhỏ. Cùng một
  mạng vì vậy học được cả mô hình có điều kiện lẫn không điều kiện.
- **Khi sinh:** hai dự đoán được kết hợp. Với flow matching, dạng mà P-Flow sử dụng [16] là:

$$\tilde{v}(x_t, t, c) = v_\theta(x_t, t, c) + \gamma\,\big(v_\theta(x_t, t, c) - v_\theta(x_t, t, \varnothing)\big), \qquad \gamma \ge 0.$$

Với $\gamma = 0$ thì không có guidance. Hiệu số $v_\theta(\cdot, c) - v_\theta(\cdot, \varnothing)$ là hướng làm mẫu "giống
điều kiện $c$ hơn". Đi thêm theo hướng này giúp lời đọc rõ hơn, giống giọng hơn. Cái giá phải trả:

- mẫu kém đa dạng hơn, và có thể có tạp âm nếu $\gamma$ quá lớn;
- mỗi bước sinh tốn hai lần chạy mạng, nên thời gian chạy bộ giải mã tăng khoảng gấp đôi.

Trong TTS, P-Flow dùng một biến thể. Điều kiện "rỗng" là trung bình theo thời gian $\bar{h}$ của đầu ra bộ mã hóa đã kéo
dãn, nên không cần huấn luyện riêng mô hình không điều kiện [16]. Với 10 bước sinh, bật guidance ($\gamma = 1$) so với tắt
($\gamma = 0$) giảm WER từ 3,7 % xuống 2,6 % và tăng SECS từ 0,492 lên 0,544. F5-TTS mặc định dùng CFG với hệ số 2 [13].

Matcha-TTS gốc không bỏ điều kiện khi huấn luyện, nên không có mô hình không điều kiện để áp dụng CFG. Mô hình lai của đề tài
bỏ ngẫu nhiên ID và audio mẫu khi huấn luyện (chương 3), nên có sẵn điều kiện rỗng. Sửa đổi B dựa trên điểm này.

## 2.8. Tổng hợp tiếng nói tiếng Việt

### 2.8.1. Dữ liệu

Trong một thời gian dài, dữ liệu tiếng Việt dùng được cho TTS chủ yếu là các bộ nhỏ, thu âm một hoặc vài người đọc. Gần đây
đã xuất hiện các bộ dữ liệu lớn, nhiều người nói, dựng từ sách nói và video trực tuyến (Bảng 2.8).

**Bảng 2.8.** Một số bộ dữ liệu tiếng nói tiếng Việt liên quan

| Bộ dữ liệu | Quy mô | Đặc điểm | Điều kiện sử dụng |
|---|---|---|---|
| VIVOS [60] | Khoảng 15 giờ | Lời đọc thu âm cho nhận dạng tiếng nói. [11] dùng tập test (0,75 giờ, 19 người) để thử câu ngắn | Công khai |
| viVoice [61] | 1 017 giờ, 186 kênh YouTube | 24 kHz, nhiều người nói | CC BY-NC-SA, phi thương mại |
| PhoAudiobook [11] | 941 giờ, 735 người đọc | Sách nói, mẫu 10–20 giây (trung bình 11,66 s), 16 kHz | Phi thương mại |

PhoAudiobook [11] là nguồn dữ liệu chính cho mô hình nền của đề tài.

- **Quy trình dựng:**
  1. Tách giọng khỏi nhạc nền bằng Demucs [20].
  2. Nhận dạng và lấy mốc thời gian bằng Whisper-large-v3 [21].
  3. Ghép các đoạn liền nhau thành mẫu 10–20 giây.
  4. Chỉ giữ mẫu khi văn bản của Whisper-large-v3 và PhoWhisper-large [6] khớp hoàn toàn.
  5. Dùng mô hình wav2vec2-bartpho để loại các mẫu ngắn có nhiều người nói.
  6. Bỏ mẫu dưới 25 từ, cắt khoảng lặng hai đầu, chuẩn hóa độ to.
  7. Chuẩn hóa văn bản bằng một mô hình sinh chuỗi.
  8. Giới hạn tối đa 4 giờ mỗi người.

  Từ khoảng 23 000 giờ sách nói gốc, quy trình còn lại 1 400 giờ trước bước giới hạn và 941 giờ sau đó.
- **Chia tập theo người nói:**
  - huấn luyện: 940 giờ, 710 người;
  - kiểm định: 0,5 giờ, 5 người;
  - kiểm tra với người đã gặp (PAB-S): 0,8 giờ, 20 người;
  - kiểm tra với người chưa gặp (PAB-U): 0,4 giờ, 20 người.

  Hai tập kiểm tra đã được nhóm tác giả nghe và sửa văn bản bằng tay.

Mục 3.3 đối chiếu quy trình dữ liệu của đề tài với quy trình này.

### 2.8.2. Các hệ thống

**Dịch vụ thương mại.** Một số doanh nghiệp trong nước cung cấp dịch vụ TTS tiếng Việt chất lượng tốt, như FPT.AI, Viettel AI
và Zalo AI. Đây đều là hệ thống đóng (mục 1.2).

<!-- Cần bổ sung 1–2 tài liệu về TTS tiếng Việt trước học sâu (tổng hợp ghép đơn vị, HMM) nếu thầy yêu cầu phần lịch sử. -->

**Hệ thống mở:**

- **viXTTS** [12] tinh chỉnh XTTS-v2.0.3 cho tiếng Việt: mở rộng bộ tách từ, rồi huấn luyện trên viVoice. Mô hình phát hành
  theo Coqui Public Model License. Thẻ mô hình tự ghi nhận chất lượng kém với câu dưới 10 từ: đầu ra không ổn định và có âm
  lạ ở cuối.
- **Các mô hình của bài PhoAudiobook.** Nhóm tác giả [11] huấn luyện VALL-E, VoiceCraft [62] và XTTS-v2 trên PhoAudiobook,
  rồi so sánh với viXTTS (Bảng 2.9).
- **F5-TTS-Vietnamese** [14] là bản F5-TTS do cộng đồng tinh chỉnh, phát hành theo giấy phép MIT. Theo mô tả của tác giả,
  mô hình được tinh chỉnh trên khoảng 1 000 giờ dữ liệu.

**Bảng 2.9.** Tỉ lệ lỗi từ (%) trên tập câu ngắn VIVOS, trích từ Bảng 2 của [11]. Các mô hình có hậu tố PAB được huấn luyện
trên PhoAudiobook.

| Hệ thống | WER (%) |
|---|---|
| Audio thật | 5,14 |
| VALL-E (PAB) | 12,63 |
| VoiceCraft (PAB) | 13,53 |
| XTTS-v2 (PAB) | 37,81 |
| viXTTS | 37,81 |

Trên hai tập PAB-S và PAB-U gồm các câu sách nói dài, XTTS-v2 (PAB) chỉ có WER 4,16 % và 4,31 %. Nhóm tác giả nhận định lỗi
trên câu ngắn đến từ chính kiến trúc XTTS-v2, chứ không phải từ dữ liệu: với câu ngắn, mô hình thường sinh thêm lời thừa ở
cuối [11]. Kết quả này cùng với nhận xét trong thẻ mô hình viXTTS cho thấy câu ngắn là điểm yếu chung của các mô hình tự hồi
quy dựa trên XTTS-v2 với tiếng Việt.

### 2.8.3. Khoảng trống

Trong phạm vi khảo sát của nhóm, còn ba khoảng trống mà đề tài hướng tới:

1. **Kích thước mô hình.** Các mô hình zero-shot mở cho tiếng Việt đều có hàng trăm triệu tham số, dạng tự hồi quy hoặc DiT.
   Chưa có lựa chọn nhỏ, chạy tốt trên CPU, có độ dài tường minh để điều khiển nhịp.
2. **Cách đánh giá.** Các báo cáo chủ yếu dùng WER, MOS, SMOS và sai số F0 trên toàn câu. Độ đúng thanh điệu theo từng thanh
   và nhịp ngắt nghỉ ít được tách riêng.
3. **Phong cách đọc.** Chưa có hệ thống nhóm giọng theo phong cách đọc kèm bằng chứng rằng khác biệt giữa các nhóm đến từ
   cách đọc, chứ không phải từ kênh thu hay giới tính người đọc.

## 2.9. Đánh giá chất lượng tổng hợp tiếng nói

### 2.9.1. Nguyên tắc chung

Chất lượng TTS được đánh giá theo hai cách:

- **Khách quan:** đo tự động bằng các mô hình và thuật toán.
- **Chủ quan:** người nghe chấm điểm.

Các chỉ số khách quan chỉ có ý nghĩa khi đặt cạnh các mốc tham chiếu đo bằng cùng công cụ:

- **Audio thật** là mốc trần của mọi chỉ số.
- **Mel thật qua vocoder** (tái tổng hợp) là mốc trần của riêng mô hình âm học: phần chênh lệch giữa audio thật và mốc này là
  lỗi của vocoder.
- **Mốc sàn**, dùng cho độ giống giọng: độ giống giữa hai người khác nhau.

Ngoài ra cần giữ ba nguyên tắc:

- Mọi cấu hình được đo trên cùng một tập kiểm tra.
- Công cụ đo và phiên bản được cố định trong suốt đề tài.
- Tập kiểm định dùng để chọn cấu hình, tập kiểm tra chỉ dùng để báo cáo. Tiêu chí đạt được viết trước khi đo (mục 1.3).

Cấu hình đo cụ thể của đề tài được trình bày ở chương 4.

### 2.9.2. Độ dễ hiểu: CER và WER

Audio sinh ra được đưa qua một hệ thống nhận dạng tiếng nói (ASR), rồi văn bản nhận dạng được so với văn bản gốc. Tỉ lệ lỗi
ký tự là

$$\text{CER} = \frac{S + D + I}{N},$$

trong đó $S$, $D$, $I$ là số ký tự bị thay, bị mất và bị thêm theo căn chỉnh khoảng cách Levenshtein [85], và $N$ là số ký tự của
văn bản gốc. WER tính tương tự theo từ. Như đã nói ở mục 2.2.1, với tiếng Việt WER chính là tỉ lệ lỗi âm tiết.

Có ba điểm cần lưu ý:

- **Chuẩn hóa cả hai văn bản như nhau trước khi so:** chữ thường, bỏ dấu câu, viết số thành chữ.
- **ASR cũng có lỗi.** CER đo trên audio thật là mức sàn của phép đo, nên luôn được báo cáo cạnh CER của audio sinh.
- **Không dùng chính ASR đã tạo văn bản huấn luyện.** Nếu văn bản huấn luyện do một ASR tạo ra, đo bằng chính ASR đó thì
  audio thật gần như tự khớp 0 %, và phép đo mất mốc so sánh. Vì vậy nên đo bằng một mô hình khác, ví dụ một kích thước
  khác của PhoWhisper [6], mô hình Whisper [21] tinh chỉnh cho tiếng Việt.

### 2.9.3. Độ giống giọng

Độ giống giọng khách quan thường đo bằng độ tương đồng cosine giữa hai vector giọng do một mô hình mã hóa người nói trích ra
(speaker encoder cosine similarity, SECS), theo định nghĩa dùng trong YourTTS [50]:

$$\text{SECS}(a, b) = \frac{e(a) \cdot e(b)}{\|e(a)\|\, \|e(b)\|},$$

trong đó $e(\cdot)$ là vector do một mô hình xác minh người nói trích ra. Hai mô hình thường được dùng:

- **ECAPA-TDNN** [8]. Mạng TDNN với các khối SE-Res2Net, có gộp đặc trưng từ nhiều lớp và gộp thống kê có trọng số chú ý,
  huấn luyện trên VoxCeleb. Bản huấn luyện sẵn của SpeechBrain cho vector 192 chiều.
- **WavLM-TDNN.** Đặc trưng của mô hình tự giám sát WavLM [63], tinh chỉnh cho xác minh người nói. Đây là công cụ mà VALL-E
  [17] và P-Flow [16] dùng, nên cho phép so sánh với các bài báo đó.

Đề tài dùng ECAPA-TDNN làm chỉ số chính, và dùng WavLM khi cần đối chiếu với các bài báo trên (chương 4).

Tùy câu hỏi cần trả lời, audio sinh ra được so với các mốc khác nhau:

- **SECS cặp:** so với câu thật cùng nội dung của cùng người đọc. Đo mức gần với lời đọc thật.
- **SECS với audio mẫu:** theo giao thức zero-shot của VALL-E và P-Flow.
- **SECS tâm:** so với vector trung bình của nhiều câu thật của người đó. Ít phụ thuộc vào một câu cụ thể.
- **Độ chính xác nhận dạng giọng:** vector tâm gần nhất có đúng là của người cần đọc không, khi xét trong mọi giọng.

Giá trị tuyệt đối của SECS phụ thuộc mô hình trích vector. Ví dụ, với WavLM-TDNN, mốc trần trong bài P-Flow chỉ là 0,64. Vì
vậy SECS chỉ so được giữa các hệ thống đo bằng cùng một công cụ. Kết quả nên được đọc theo vị trí giữa hai mốc:

- **Mốc trần:** SECS giữa hai câu thật khác nhau của cùng một người.
- **Mốc sàn:** SECS giữa hai người khác nhau.

Mô hình xác minh người nói được huấn luyện để bỏ qua nội dung và cách nói, nên SECS ít nhạy với phong cách đọc. Phần này cần
được bổ sung bằng đánh giá nghe (mục 2.9.6).

### 2.9.4. Thanh điệu và cao độ

**Trích F0.** Đề tài dùng phương pháp tự tương quan của Praat [64], [65]. Phương pháp này ước lượng F0 trên từng khung ngắn
(ví dụ 5 ms), trong một khoảng [sàn, trần] đặt trước. Hai lỗi thường gặp:

- nhảy quãng tám, tức F0 bị nhân đôi hoặc chia đôi;
- báo vô thanh ở đoạn giọng kẹt hoặc thanh quản hóa (mục 2.2.2).

Có thể giảm lỗi bằng cách trích hai lượt. Lượt đầu dùng khoảng rộng. Lượt sau dùng khoảng hẹp suy từ phân vị F0 của chính
người đọc.

**Thang đo cao độ.** Cao độ thường được so trên thang logarit: nửa cung, hoặc cent, với 1 nửa cung bằng 100 cent [80]:

$$\text{st}(f) = 12 \log_2 \frac{f}{f_{\text{ref}}}.$$

Lấy $f_{\text{ref}}$ là F0 trung vị của người đọc thì các giọng có âm vực khác nhau được đặt về cùng một gốc, như ở Hình 2.3.

**F0 RMSE.** Chỉ số khách quan thường dùng để so cao độ của audio sinh với audio thật cùng câu là căn bậc hai của trung bình
bình phương sai lệch F0 (F0 RMSE), tính bằng cent. XPhoneBERT [89] dùng chỉ số này để đánh giá TTS tiếng Việt. Hai audio
thường dài khác nhau, nên được dóng khung với nhau bằng DTW [90] trước, rồi chỉ so ở các khung hữu thanh ở cả hai bên
(tập $V$):

$$\text{F0 RMSE} = \sqrt{\frac{1}{|V|} \sum_{t \in V} \Big(1200 \log_2 \frac{f_{\text{sinh}}(t)}{f_{\text{thật}}(t)}\Big)^2}.$$

Chỉ số được báo cáo theo từng giọng, từng phong cách và từng chế độ để trả lời RQ2. Ngoài ra, dấu thanh là một phần của chữ
viết tiếng Việt. Khi ASR nghe ra sai thanh thì lỗi đó đã được tính trong CER, WER (mục 2.9.2). Tuy vậy, mô hình ngôn ngữ
trong ASR có thể tự sửa thanh theo ngữ cảnh, nên CER chỉ bắt được một phần lỗi thanh. Có ba giới hạn cần nhớ khi đọc kết quả:

- **F0 RMSE gộp cả thanh lẫn ngữ điệu**, nên không cho biết riêng thanh nào sai. Để xem từng thanh, đề tài vẽ đường F0
  trung bình theo thanh của audio sinh cạnh audio thật, theo cách của Hình 2.3 [81]. Ranh giới âm tiết lấy bằng căn chỉnh
  cưỡng bức giữa văn bản và audio, ví dụ bộ căn chỉnh CTC đa ngôn ngữ MMS [66], dùng cùng một công cụ cho audio thật và mọi
  cấu hình.
- **So với một lần đọc thật** thì phép đo phạt cả những biến thể hợp lệ.
- **Thanh ngã và thanh nặng** có sai số đo lớn hơn ngay trên audio thật (mục 2.2.2).

### 2.9.5. Nhịp điệu và khoảng ngừng

Các chỉ số nhịp được tính trên từng câu, so với câu thật cùng nội dung:

- **Tốc độ đọc:** số âm tiết chia cho thời gian.
- **Tỉ lệ độ dài:** độ dài câu sinh chia cho độ dài câu thật. Giá trị nhỏ hơn 1 nghĩa là câu bị đọc ngắn đi (mục 2.7.1).
- **Khoảng ngừng.** Một khung 10 ms được coi là lặng nếu năng lượng của nó thấp hơn phân vị 99 % năng lượng của chính câu đó
  một ngưỡng cho trước, ví dụ 25 dB như trong [67]. Khoảng lặng bên trong câu dài từ 0,2 s trở lên được tính là một khoảng
  ngừng. Ngưỡng tương đối theo từng câu nên phép đo không phụ thuộc độ to và ít bị ảnh hưởng bởi nhiễu nền. Từ đó tính số
  khoảng ngừng và tổng thời gian ngừng mỗi câu.
- **nPVI** [68] đo độ biến thiên độ dài giữa các âm tiết liền nhau, đã chuẩn hóa theo tốc độ đọc:

$$\text{nPVI} = \frac{100}{m - 1} \sum_{k=1}^{m-1} \left| \frac{d_k - d_{k+1}}{(d_k + d_{k+1})/2} \right|,$$

với $d_k$ là độ dài âm tiết thứ $k$ và $m$ là số âm tiết.

### 2.9.6. Độ tự nhiên: UTMOS và khảo sát nghe

**UTMOS** [10] là hệ thống dự đoán điểm MOS tự động. Hệ thống kết hợp:

- các "bộ học mạnh": mô hình tự giám sát wav2vec 2.0 tinh chỉnh, kèm BLSTM;
- các "bộ học yếu": hồi quy ridge và SVM trên đặc trưng tự giám sát.

UTMOS đứng đầu nhiều chỉ số ở cuộc thi VoiceMOS 2022. Tuy nhiên, mô hình được huấn luyện trên điểm chấm cho tiếng nói tổng
hợp tiếng Anh. Với tiếng Việt, UTMOS chỉ nên dùng để so sánh tương đối giữa các cấu hình trên cùng một tập câu, không dùng
như điểm tuyệt đối.

**Khảo sát nghe** là thước đo chuẩn. Có bốn hình thức chính:

- **MOS:** người nghe chấm độ tự nhiên theo thang năm mức của ITU-T P.800 [69]: 5 rất tốt, 4 tốt, 3 trung bình, 2 kém,
  1 rất kém.
- **SMOS:** chấm độ giống giọng từ 1 đến 5, so với một bản ghi thật của cùng người đọc (khác câu), chỉ xét âm sắc.
- **MOS phong cách:** tương tự SMOS, nhưng chỉ xét cách đọc, bỏ qua âm sắc và nội dung.
- **CMOS:** so sánh hai phiên bản của cùng một câu, chấm từ −3 đến +3.

Thiết kế khảo sát cần đảm bảo:

- câu được trình bày theo thứ tự ngẫu nhiên;
- có audio thật làm mốc;
- đủ số người nghe và số câu.

Kết quả được báo cáo bằng trung bình kèm khoảng tin cậy 95 %. Với $n$ điểm chấm có độ lệch chuẩn $s$, khoảng tin cậy theo
phân bố Student $t$ là [86]

$$\bar{x} \pm t_{0{,}975,\; n-1} \frac{s}{\sqrt{n}}.$$

Điểm chấm chịu ảnh hưởng của từng người nghe và từng câu [87], nên các điểm không độc lập với nhau. Vì vậy có thể dùng
bootstrap [88] theo người nghe và theo câu để có khoảng tin cậy thận trọng hơn.

### 2.9.7. Tốc độ sinh

Hệ số thời gian thực (real-time factor), chỉ số tốc độ mà Matcha-TTS cũng dùng để báo cáo [1],

$$\text{RTF} = \frac{\text{thời gian sinh}}{\text{độ dài âm thanh sinh ra}}$$

cho biết hệ thống nhanh hay chậm hơn thời gian thực ($\text{RTF} < 1$ là nhanh hơn). RTF phụ thuộc vào nhiều yếu tố:

- phần cứng (CPU hay GPU) và kích thước batch;
- số bước sinh;
- việc có tính cả vocoder hay không;
- việc có dùng CFG hay không, vì CFG gấp đôi số lần chạy bộ giải mã (mục 2.7.3).

Vì vậy RTF luôn được báo cáo kèm cấu hình đo.

### 2.9.8. Độ nhất quán phong cách

Để kiểm tra audio sinh ra có mang đúng phong cách đọc hay không, có thể dùng một bộ phân loại phong cách:

1. **Trích đặc trưng.** Lấy các đặc trưng nhịp và cao độ đã chuẩn hóa theo người đọc: tốc độ đọc, khoảng ngừng, dải và độ
   biến thiên F0 theo nửa cung, nPVI.
2. **Huấn luyện trên audio thật.** Bộ phân loại (ví dụ hồi quy logistic) được huấn luyện trên audio thật, kiểm định chéo theo
   kiểu loại trừ từng người đọc (leave-one-speaker-out). Cách kiểm định này buộc bộ phân loại phải nhận ra phong cách ở
   những người đọc nó chưa gặp, chứ không dựa vào đặc điểm riêng của từng người.
3. **Áp dụng cho audio sinh.** Nếu audio sinh được phân loại đúng phong cách với tỉ lệ gần với audio thật, thì mô hình đã
   tái tạo được những đặc trưng làm nên phong cách đó.

Khi mỗi phong cách có ít người đọc, hoặc mỗi phong cách chỉ có một kênh thu, bộ phân loại vẫn có thể học nhầm đặc điểm của
kênh thu. Phân tích cho RQ3 phải tính đến yếu tố này, ví dụ bằng cách so sánh hai bộ truyện thu ở hai thời điểm khác nhau của
cùng một người đọc (mục 3.2.3).

**Bảng 2.10.** Tóm tắt các chỉ số đánh giá

| Khía cạnh | Chỉ số | Công cụ | Mốc tham chiếu |
|---|---|---|---|
| Độ dễ hiểu | CER, WER (âm tiết) | ASR tiếng Việt (PhoWhisper), khác ASR tạo nhãn | CER của audio thật |
| Độ giống giọng | SECS cặp, SECS tâm, SECS với audio mẫu; độ chính xác nhận dạng giọng | ECAPA-TDNN, WavLM-TDNN | Trần: hai câu thật cùng người; sàn: hai người khác nhau |
| Thanh điệu, cao độ | F0 RMSE (cent, dóng DTW); đường F0 trung bình theo thanh | Praat; căn chỉnh MMS cho ranh giới âm tiết | Audio thật cùng câu |
| Nhịp | Tốc độ đọc, tỉ lệ độ dài, số và tổng thời gian ngừng, nPVI | Năng lượng theo khung, căn chỉnh | Audio thật cùng câu |
| Phong cách | Độ chính xác phân loại phong cách; MOS phong cách | Hồi quy logistic, loại trừ từng người đọc | Độ chính xác trên audio thật |
| Độ tự nhiên | UTMOS (tương đối); MOS, CMOS | UTMOS; khảo sát nghe | Audio thật, mel thật qua vocoder |
| Tốc độ | RTF | Đo thời gian trên phần cứng cố định | – |

## 2.10. Tóm tắt chương

Chương này đã trình bày các nền tảng mà đề tài sử dụng, gồm:

- cách biểu diễn âm thanh bằng mel-spectrogram;
- các đặc điểm của tiếng Việt mà một hệ thống TTS phải xử lý: thanh điệu, ngữ điệu, nhịp và chuẩn hóa văn bản;
- họ mô hình flow matching và mô hình Matcha-TTS;
- vocoder HiFi-GAN;
- các hướng tổng hợp nhiều giọng và zero-shot, trong đó P-Flow là hướng gần nhất;
- lý do bộ dự đoán độ dài tất định làm lời nói ngắn đi;
- classifier-free guidance;
- tình hình TTS tiếng Việt;
- các phương pháp đánh giá.

Bảng 2.11 nối từng nội dung với nơi nó được dùng trong các chương sau.

**Bảng 2.11.** Liên hệ giữa cơ sở lý thuyết và các chương sau

| Nội dung | Mục | Dùng ở |
|---|---|---|
| Mel-spectrogram, cấu hình 22 050 Hz, 80 dải | 2.1.2 | Chuẩn hóa âm thanh khi dựng dữ liệu (mục 3.3.1); mọi mô hình (chương 3) |
| Thanh điệu, ngữ điệu, nhịp | 2.2.2–2.2.3 | RQ2, RQ3; đặc trưng phong cách trên audio thật (mục 3.8.2); đánh giá thanh điệu và phong cách (chương 4) |
| Chuẩn hóa văn bản, chuyển âm vị | 2.2.4 | Xử lý văn bản và phiên âm (mục 3.4) |
| Flow matching, OT-CFM | 2.3 | Bộ giải mã; bộ dự đoán độ dài xác suất (chương 3) |
| Matcha-TTS | 2.4 | Nền của toàn bộ mô hình (chương 3) |
| HiFi-GAN, tinh chỉnh trên mel GTA | 2.5.5 | Tinh chỉnh vocoder (chương 3, chương 4) |
| Audio mẫu kiểu P-Flow | 2.6.3–2.6.4 | Mô hình nền lai ID + audio mẫu (chương 3) |
| Độ hụt của bộ độ dài tất định, độ dài xác suất | 2.7.1–2.7.2 | Sửa đổi C (chương 3); kết quả mô hình nền và nhịp (chương 4) |
| Classifier-free guidance | 2.7.3 | Sửa đổi B (chương 3) |
| PhoAudiobook | 2.8.1 | Dữ liệu huấn luyện trước (mục 3.2.1, 3.6.1) |
| Các phương pháp đánh giá | 2.9 | Tập đánh giá (mục 3.7); thiết lập và kết quả thực nghiệm (chương 4) |

---

### Tài liệu trích trong chương 2

Các tài liệu [1]–[21] giữ số của chương 1; dưới đây chỉ liệt kê những tài liệu được trích trong chương này.

[1] S. Mehta, R. Tu, J. Beskow, É. Székely, and G. E. Henter, "Matcha-TTS: A fast TTS architecture with conditional flow
matching," in *Proc. IEEE ICASSP*, 2024, pp. 11341–11345.

[2] J. Kim, S. Kim, J. Kong, and S. Yoon, "Glow-TTS: A generative flow for text-to-speech via monotonic alignment search,"
in *Proc. NeurIPS*, vol. 33, 2020, pp. 8067–8077.

[3] Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le, "Flow matching for generative modeling," in *Proc. ICLR*,
2023.

[4] J. Kong, J. Kim, and J. Bae, "HiFi-GAN: Generative adversarial networks for efficient and high fidelity speech
synthesis," in *Proc. NeurIPS*, vol. 33, 2020, pp. 17022–17033.

[5] S. Mehta, H. Lameris, R. Punmiya, J. Beskow, É. Székely, and G. E. Henter, "Should you use a probabilistic duration
model in TTS? Probably! Especially for spontaneous speech," in *Proc. Interspeech*, 2024. https://arxiv.org/abs/2406.05401

[6] T.-T. Le, L. T. Nguyen, and D. Q. Nguyen, "PhoWhisper: Automatic speech recognition for Vietnamese," in *Proc. ICLR
Tiny Papers Track*, 2024.

[8] B. Desplanques, J. Thienpondt, and K. Demuynck, "ECAPA-TDNN: Emphasized channel attention, propagation and aggregation
in TDNN based speaker verification," in *Proc. Interspeech*, 2020, pp. 3830–3834.

[9] J. Kim, J. Kong, and J. Son, "Conditional variational autoencoder with adversarial learning for end-to-end
text-to-speech," in *Proc. ICML*, PMLR vol. 139, 2021, pp. 5530–5540.

[10] T. Saeki, D. Xin, W. Nakata, T. Koriyama, S. Takamichi, and H. Saruwatari, "UTMOS: UTokyo-SaruLab system for VoiceMOS
Challenge 2022," in *Proc. Interspeech*, 2022, pp. 4521–4525.

[11] T. Vu, L. T. Nguyen, and D. Q. Nguyen, "Zero-shot text-to-speech for Vietnamese," in *Proc. 63rd Annu. Meeting Assoc. Comput. Linguistics (Vol. 2: Short Papers)*, Vienna, Austria, 2025, pp. 1042–1049.

[12] capleaf, "viXTTS," Hugging Face. https://huggingface.co/capleaf/viXTTS

[13] Y. Chen et al., "F5-TTS: A fairytaler that fakes fluent and faithful speech with flow matching," arXiv:2410.06885,
2024. (Bản hội nghị: *Proc. ACL*, 2025.)

[14] "F5-TTS-Vietnamese," GitHub. https://github.com/nguyenthienhy/F5-TTS-Vietnamese

[15] E. Casanova et al., "XTTS: A massively multilingual zero-shot text-to-speech model," in *Proc. Interspeech*, 2024.

[16] S. Kim et al., "P-Flow: A fast and data-efficient zero-shot TTS through speech prompting," in *Proc. NeurIPS*, 2023.

[17] C. Wang et al., "Neural codec language models are zero-shot text to speech synthesizers," arXiv:2301.02111, 2023.

[18] Li et al., "Time-layer adaptive alignment for speaker similarity in flow-matching based zero-shot TTS,"
arXiv:2511.09995, 2025.

[19] J. Ho and T. Salimans, "Classifier-free diffusion guidance," arXiv:2207.12598, 2022.

[20] S. Rouard, F. Massa, and A. Défossez, "Hybrid transformers for music source separation," in *Proc. IEEE ICASSP*, 2023.

[21] A. Radford et al., "Robust speech recognition via large-scale weak supervision," in *Proc. ICML*, 2023.

[22] X. Tan, T. Qin, F. Soong, and T.-Y. Liu, "A survey on neural speech synthesis," arXiv:2106.15561, 2021.

[23] S. S. Stevens, J. Volkmann, and E. B. Newman, "A scale for the measurement of the psychological magnitude pitch,"
*J. Acoust. Soc. Am.*, vol. 8, no. 3, pp. 185–190, 1937.

[24] J. Shen et al., "Natural TTS synthesis by conditioning WaveNet on mel spectrogram predictions," in *Proc. IEEE
ICASSP*, 2018, pp. 4779–4783.

[25] Y. Ren et al., "FastSpeech 2: Fast and high-quality end-to-end text to speech," in *Proc. ICLR*, 2021.

[26] V. Popov, I. Vovk, V. Gogoryan, T. Sadekova, and M. Kudinov, "Grad-TTS: A diffusion probabilistic model for
text-to-speech," in *Proc. ICML*, PMLR vol. 139, 2021.

[27] Đoàn Thiện Thuật, *Ngữ âm tiếng Việt*. Hà Nội: NXB Đại học Quốc gia Hà Nội. *(Cần ghi năm của bản tái bản sử dụng.)*

[28] J. P. Kirby, "Vietnamese (Hanoi Vietnamese)," *J. Int. Phonetic Assoc.*, vol. 41, no. 3, pp. 381–392, 2011.

[29] Nguyễn Văn Lợi and J. A. Edmondson, "Tones and voice quality in modern northern Vietnamese: Instrumental case
studies," *Mon-Khmer Studies*, vol. 28, 1998.

[30] A. Michaud, "Final consonants and glottalization: New perspectives from Hanoi Vietnamese," *Phonetica*, vol. 61,
no. 2–3, pp. 119–146, 2004.

[31] Đỗ Thế Dũng, Trần Thiên Hương, and G. Boulakia, "Intonation in Vietnamese," in *Intonation Systems: A Survey of
Twenty Languages*, D. Hirst and A. Di Cristo, Eds. Cambridge: Cambridge University Press, 1998.

[32] R. Sproat, A. W. Black, S. Chen, S. Kumar, M. Ostendorf, and C. Richards, "Normalization of non-standard words,"
*Computer Speech & Language*, vol. 15, no. 3, pp. 287–333, 2001.

[33] eSpeak NG, "eSpeak NG text-to-speech," GitHub. https://github.com/espeak-ng/espeak-ng

[34] M. Brunelle, "Tone perception in Northern and Southern Vietnamese," *J. Phonetics*, vol. 37, no. 1, pp. 79–96, 2009.

[35] D. J. Rezende and S. Mohamed, "Variational inference with normalizing flows," in *Proc. ICML*, 2015.

[36] D. P. Kingma and P. Dhariwal, "Glow: Generative flow with invertible 1×1 convolutions," in *Proc. NeurIPS*, 2018.

[37] J. Ho, A. Jain, and P. Abbeel, "Denoising diffusion probabilistic models," in *Proc. NeurIPS*, 2020.

[38] Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, and B. Poole, "Score-based generative modeling through
stochastic differential equations," in *Proc. ICLR*, 2021.

[39] R. T. Q. Chen, Y. Rubanova, J. Bettencourt, and D. Duvenaud, "Neural ordinary differential equations," in *Proc.
NeurIPS*, 2018.

[40] A. Tong, K. Fatras, N. Malkin, G. Huguet, Y. Zhang, J. Rector-Brooks, G. Wolf, and Y. Bengio, "Improving and
generalizing flow-based generative models with minibatch optimal transport," *Trans. Mach. Learn. Res.*, 2024.

[41] A. Vaswani et al., "Attention is all you need," in *Proc. NeurIPS*, 2017.

[42] J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu, "RoFormer: Enhanced transformer with rotary position embedding,"
*Neurocomputing*, vol. 568, 2024.

[43] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in *Proc.
MICCAI*, 2015.

[44] S.-g. Lee, W. Ping, B. Ginsburg, B. Catanzaro, and S. Yoon, "BigVGAN: A universal neural vocoder with large-scale
training," in *Proc. ICLR*, 2023.

[45] I. Goodfellow et al., "Generative adversarial nets," in *Proc. NeurIPS*, 2014.

[46] X. Mao, Q. Li, H. Xie, R. Y. K. Lau, Z. Wang, and S. P. Smolley, "Least squares generative adversarial networks," in
*Proc. IEEE ICCV*, 2017.

[47] K. Kumar et al., "MelGAN: Generative adversarial networks for conditional waveform synthesis," in *Proc. NeurIPS*,
2019.

[48] D. Snyder, D. Garcia-Romero, G. Sell, D. Povey, and S. Khudanpur, "X-vectors: Robust DNN embeddings for speaker
recognition," in *Proc. IEEE ICASSP*, 2018.

[49] Y. Jia et al., "Transfer learning from speaker verification to multispeaker text-to-speech synthesis," in *Proc.
NeurIPS*, 2018.

[50] E. Casanova et al., "YourTTS: Towards zero-shot multi-speaker TTS and zero-shot voice conversion for everyone," in
*Proc. ICML*, 2022.

[51] A. Défossez, J. Copet, G. Synnaeve, and Y. Adi, "High fidelity neural audio compression," *Trans. Mach. Learn. Res.*,
2023.

[52] J. Kahn et al., "Libri-Light: A benchmark for ASR with limited or no supervision," in *Proc. IEEE ICASSP*, 2020.

[53] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever, "Language models are unsupervised multitask
learners," OpenAI technical report, 2019.

[54] M. Le et al., "Voicebox: Text-guided multilingual universal speech generation at scale," in *Proc. NeurIPS*, 2023.

[55] W. Peebles and S. Xie, "Scalable diffusion models with transformers," in *Proc. IEEE/CVF ICCV*, 2023.

[56] S. Woo et al., "ConvNeXt V2: Co-designing and scaling ConvNets with masked autoencoders," in *Proc. IEEE/CVF CVPR*,
2023.

[57] H. He et al., "Emilia: An extensive, multilingual, and diverse speech dataset for large-scale speech generation," in
*Proc. IEEE SLT*, 2024.

[58] A. van den Oord et al., "WaveNet: A generative model for raw audio," arXiv:1609.03499, 2016.

[59] H. Zen et al., "LibriTTS: A corpus derived from LibriSpeech for text-to-speech," in *Proc. Interspeech*, 2019.

[60] H.-T. Luong and H.-Q. Vu, "A non-expert Kaldi recipe for Vietnamese speech recognition system," in *Proc. WLSI/OIAF4HLT
Workshop*, 2016, pp. 51–55.

[61] capleaf, "viVoice," Hugging Face dataset. https://huggingface.co/datasets/capleaf/viVoice

[62] P. Peng, P.-Y. Huang, S.-W. Li, A. Mohamed, and D. Harwath, "VoiceCraft: Zero-shot speech editing and text-to-speech
in the wild," in *Proc. ACL*, 2024.

[63] S. Chen et al., "WavLM: Large-scale self-supervised pre-training for full stack speech processing," *IEEE J. Sel.
Topics Signal Process.*, vol. 16, no. 6, pp. 1505–1518, 2022.

[64] P. Boersma, "Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled
sound," *Proc. Institute of Phonetic Sciences, University of Amsterdam*, vol. 17, pp. 97–110, 1993.

[65] P. Boersma and D. Weenink, "Praat: Doing phonetics by computer," phần mềm. https://www.praat.org

[66] V. Pratap et al., "Scaling speech technology to 1,000+ languages," *J. Mach. Learn. Res.*, vol. 25, 2024.

[67] N. H. de Jong and T. Wempe, "Praat script to detect syllable nuclei and measure speech rate automatically," *Behavior
Research Methods*, vol. 41, no. 2, pp. 385–390, 2009.

[68] E. Grabe and E. L. Low, "Durational variability in speech and the rhythm class hypothesis," in *Papers in Laboratory
Phonology 7*, C. Gussenhoven and N. Warner, Eds. Berlin: Mouton de Gruyter, 2002, pp. 515–546.

[69] ITU-T, "Methods for subjective determination of transmission quality," Recommendation P.800, 1996.

*(Bổ sung 30/11/2026; [70]–[72] thuộc chương 3.)*

[73] X. Tan, *Neural Text-to-Speech Synthesis*. Singapore: Springer, 2023. (Artificial Intelligence: Foundations, Theory,
and Algorithms.)

[74] L. R. Rabiner and R. W. Schafer, *Theory and Applications of Digital Speech Processing*. Upper Saddle River, NJ:
Pearson, 2011.

[75] J. B. Allen and L. R. Rabiner, "A unified approach to short-time Fourier analysis and synthesis," *Proc. IEEE*,
vol. 65, no. 11, pp. 1558–1564, 1977.

[76] S. B. Davis and P. Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in
continuously spoken sentences," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 28, no. 4, pp. 357–366, 1980.

[77] D. O'Shaughnessy, *Speech Communication: Human and Machine*. Reading, MA: Addison-Wesley, 1987.

[78] B. McFee, C. Raffel, D. Liang, D. P. W. Ellis, M. McVicar, E. Battenberg, and O. Nieto, "librosa: Audio and music
signal analysis in Python," in *Proc. 14th Python in Science Conf. (SciPy)*, 2015, pp. 18–25.

[79] M. Slaney, "Auditory Toolbox, Version 2," Interval Research Corporation, Tech. Rep. 1998-010, 1998.

[80] J. 't Hart, R. Collier, and A. Cohen, *A Perceptual Study of Intonation: An Experimental-Phonetic Approach to Speech
Melody*. Cambridge, UK: Cambridge University Press, 1990.

[81] Y. Xu, "ProsodyPro — A tool for large-scale systematic prosody analysis," in *Proc. Tools and Resources for the
Analysis of Speech Prosody (TRASP 2013)*, Aix-en-Provence, France, 2013, pp. 7–10.

[82] C. M. Bishop, *Pattern Recognition and Machine Learning*. New York: Springer, 2006. (Mục 1.5.5: nghiệm tối ưu của
sai số bình phương là kỳ vọng có điều kiện.)

[83] T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd ed. Hoboken, NJ: Wiley, 2006. (Định lý 2.6.2:
bất đẳng thức Jensen.)

[84] N. L. Johnson, S. Kotz, and N. Balakrishnan, *Continuous Univariate Distributions*, vol. 1, 2nd ed. New York: Wiley,
1994. (Chương 14: phân bố log-chuẩn.)

[85] V. I. Levenshtein, "Binary codes capable of correcting deletions, insertions, and reversals," *Soviet Physics
Doklady*, vol. 10, no. 8, pp. 707–710, 1966.

[86] D. C. Montgomery and G. C. Runger, *Applied Statistics and Probability for Engineers*, 7th ed. Hoboken, NJ: Wiley,
2018. (Khoảng tin cậy của trung bình khi chưa biết phương sai.)

[87] A. Rosenberg and B. Ramabhadran, "Bias and statistical significance in evaluating speech synthesis with mean opinion
scores," in *Proc. Interspeech*, Stockholm, Sweden, 2017, pp. 3976–3980.

[88] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York: Chapman & Hall, 1993.

[89] L. T. Nguyen, T. Pham, and D. Q. Nguyen, "XPhoneBERT: A pre-trained multilingual model for phoneme representations
for text-to-speech," in *Proc. Interspeech*, Dublin, Ireland, 2023, pp. 5506–5510.

[90] H. Sakoe and S. Chiba, "Dynamic programming algorithm optimization for spoken word recognition," *IEEE Trans.
Acoust., Speech, Signal Process.*, vol. 26, no. 1, pp. 43–49, 1978.
