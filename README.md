# patrolvl-lab

Kiểm chứng số học chính xác (phân số `Fraction`, thư viện chuẩn thuần) các con số
headline của **PATROL-VL** — kiến trúc kiểm tra video giám sát hai nhịp: neo ngữ nghĩa
VLM mỗi 5 giây (0,2 Hz) cộng tiềm năng chuyển động 6.816 tham số ở 1 Hz, điểm
`s(t) = z(k) + u(t) − u(k)` không trôi.

Nguồn duy nhất đã đọc: abstract arXiv:2612.44094 (Yaoyuan Yan, Haoxiang Jie, Haitao Ye,
Kailin Wang; nộp 28/12/2026). Lab **không** tái lập hệ gốc hay dataset; nó hình thức hoá
những gì các con số đã công bố hàm ý, chặn được, hoặc còn để ngỏ. Abstract không nêu
AUC tuyệt đối của baseline giữ điểm, độ dài video/đoạn bất thường, hay mẫu số của phân rã
cặp ~81%.

## Phát hiện chính

- **Ngân sách gọi VLM sát sàn ngây thơ nhưng không chạm sàn:** cắt 79,64% nghĩa là còn
  509/2500 = 20,36% số lần gọi dense 1 Hz, trong khi neo thuần 1-trong-5 chỉ còn đúng
  20%. Phần thừa 9/2500 = 0,36 điểm (1,8% trên sàn) phải đến từ gọi QA/gọi thêm hoặc
  hiệu ứng biên — abstract không phân rã. Mỗi giờ stream: ~732,96 lần gọi VLM,
  ~2.867,04 tick bỏ qua, tổng compute tick bỏ qua chỉ 1,606 giây/giờ.
- **Tăng tốc 4,89× gần chạm trần do cắt gọi:** nếu thời gian tỉ lệ đúng với số lần gọi,
  trần là 2500/509 ≈ 4,9116×; 4,89× đạt 99,56% trần đó. Mô hình hai chi phí
  (tick gọi giá T, tick bỏ qua 0,56 ms) hàm ý T ≈ 496,1 ms cho một tick VLM dense —
  có điều kiện: neo được tính giá như gọi dense và không overhead nào khác.
- **Hai gain AUC tách hẳn nhau:** UCF-Crime +3,30 điểm CI [1,30; 5,26] (SE hàm ý ~1,01,
  z≈3,27), ShanghaiTech zero-shot +11,54 điểm CI [6,44; 16,71] (SE ~2,62, z≈4,40).
  Tỉ lệ gain 577/165 ≈ 3,497; hai CI không chồng nhau, cách nhau 1,18 điểm. Trần AUC
  baseline giữ điểm: ≤96,70 (UCF) và ≤88,46 (ShanghaiTech).
- **~81% gain từ đảo thứ tự xuyên biên:** tương ứng 2,673/9,3474 điểm xuyên biên và
  0,627/2,1926 điểm phá hoà nội khối. Nhưng hình học đồ chơi (một đoạn bất thường,
  video 600 giây, khối 5 giây) cho cặp dương–âm nội khối tối đa 0,4034% tổng cặp, nên
  gain phá hoà nội khối trần chỉ ~0,20 điểm — thấp hơn hẳn 0,627 điểm hàm ý. Vậy video
  thật phải ngắn hơn, bất thường phân mảnh hơn, hoặc phân rã được điều kiện hoá khác;
  đây là điểm cần đối chiếu toàn văn.
- **QA của reader:** 87,70% trên 512 câu chỉ khớp một số đếm duy nhất: 449/512 =
  87,6953% (63 câu sai), Wilson 95% CI [84,57%; 90,26%].
- **Bất đối xứng tham số:** reader ~4B so với tiềm năng chuyển động 6.816 tham số là
  tỉ lệ ~586.854×; 222 token cho cửa sổ 4 giây, lưới 8×8 = 64 ô.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 benchmarks/bench.py             # 7 bảng kiểm chứng
```

## English summary

Exact-arithmetic audit of PATROL-VL's headline numbers (arXiv:2612.44094, abstract
only): the 79.64% VLM-call cut leaves 20.36% of dense calls, 0.36 points above the
naive 1-in-5 anchor floor; the 4.89x speedup is 99.56% of the call-only cap and implies
a ~496 ms dense tick under a two-cost model; the +3.30/+11.54 AUC gains have disjoint
CIs; the ~19% intra-block tie-breaking share exceeds a single-run long-video geometry
ceiling; and 87.70% on 512 questions pins down exactly 449 correct.
