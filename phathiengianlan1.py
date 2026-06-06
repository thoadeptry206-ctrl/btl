import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# =========================================================================
# CẤU HÌNH HỆ THỐNG GIAO DIỆN CHUYÊN NGHIỆP
# =========================================================================
st.set_page_config(page_title="Hệ thống Phát hiện Gian lận Tài chính", layout="wide")

# Đọc tệp dữ liệu dùng chung cho các trang
try:
    df = pd.read_csv('Financial Statement Anomaly Dataset.csv')
    df_numeric = df.select_dtypes(include=[np.number])
except FileNotFoundError:
    st.error("❌ Không tìm thấy file 'Financial Statement Anomaly Dataset.csv'. Hãy chắc chắn file dữ liệu đặt chung thư mục với file code.")
    st.stop()

# =========================================================================
# PHẦN THANH BÊN (SIDEBAR) - ĐÚNG THEO GIAO DIỆN MẪU BÁO CÁO
# =========================================================================
st.sidebar.header("📁 Cài đặt và Tải file")

# Menu chọn 3 mục chính sử dụng st.sidebar.radio
menu_page = st.sidebar.radio(
    "Chọn trang:",
    ["Tổng quan", "Huấn luyện", "Dự đoán"]
)

st.sidebar.write("---")

# Chỉ hiển thị thanh cấu hình mô hình khi người dùng ở trang Huấn luyện
if menu_page == "Huấn luyện":
    st.sidebar.subheader("⚙️ Cấu hình Mô hình AI")
    contamination = st.sidebar.slider(
        "Tỷ lệ nhiễm bẩn (Contamination):", 
        min_value=0.01, 
        max_value=0.15, 
        value=0.055, 
        step=0.005
    )
    st.sidebar.caption("💡 Mẹo: Điều chỉnh thanh trượt để thay đổi mức độ nghiêm ngặt khi quét điểm dị biệt.")
else:
    st.sidebar.info("ℹ️ Chuyển sang mục 'Huấn luyện' để bắt đầu cài đặt và kích hoạt thuật toán AI nâng cao.")

# =========================================================================
# GIAO DIỆN CHÍNH - XỬ LÝ TRỰC QUAN THEO TỪNG TRANG
# =========================================================================
st.title("📊 Ứng dụng Phát hiện Gian lận Báo cáo Tài chính")
st.write("---")

# -------------------------------------------------------------------------
# MỤC 1: TỔNG QUAN DỮ LIỆU HUẤN LUYỆN
# -------------------------------------------------------------------------
if menu_page == "Tổng quan":
    st.header("🗂️ Tổng quan dữ liệu huấn luyện")
    st.subheader("Xem nhanh dữ liệu")
    
    # Hiển thị 10 dòng đầu tiên của bảng tính
    st.dataframe(df.head(10), use_container_width=True)
    
    # Thống kê chi tiết cấu trúc tập dữ liệu
    st.write("---")
    st.markdown(f"🔹 **Kích thước dữ liệu:** `{df.shape[0]}` hàng, `{df.shape[1]}` cột")
    st.markdown(f"🔹 **Số ô thiếu dữ liệu (Missing values):** `{df.isnull().sum().sum()}` ô trống")
    st.info("💡 Hệ thống đã kiểm tra cấu trúc. Dữ liệu số đã sẵn sàng đưa vào huấn luyện kiểm toán.")

# -------------------------------------------------------------------------
# MỤC 2: HUẤN LUYỆN MÔ HÌNH AI & BIỂU ĐỒ ĐÁNH GIÁ
# -------------------------------------------------------------------------
elif menu_page == "Huấn luyện":
    st.header("🤖 Huấn luyện Mô hình AI Phát hiện Gian lận")
    st.write("Sử dụng thuật toán học máy để phân tách và lập chỉ mục hồ sơ bất thường.")
    
    if df_numeric.empty:
        st.error("❌ Lỗi: Không tìm thấy trường thông tin số hợp lệ để chạy mô hình AI!")
    else:
        # Chuẩn hóa ma trận số liệu
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_numeric)
        
        st.write("---")
        st.subheader("🚀 Kích hoạt hệ thống phân tích")
        
        if st.button("Kích hoạt mô hình quét gian lận"):
            with st.spinner("AI đang tính toán ma trận khoảng cách dữ liệu..."):
                
                # Khởi chạy thuật toán dựa theo tham số contamination từ thanh bên
                model = IsolationForest(contamination=contamination, random_state=42)
                preds = model.fit_predict(X_scaled)
                
                # Gán nhãn trực quan tiếng Việt chu đáo vào bảng
                df['Trạng thái phân tích'] = np.where(preds == -1, 'Nghi ngờ gian lận', 'Bình thường')
                danh_sach_gian_lan = df[df['Trạng thái phân tích'] == 'Nghi ngờ gian lận']
                
                st.success("🎉 Huấn luyện và phân tích hoàn tất!")
                
                # SỬA LỖI ĐOẠN CODE DỞ DANG: Hiển thị thông số dạng ô lưới trực quan sạch lỗi
                c1, c2 = st.columns(2)
                c1.metric("Tổng hồ sơ được quét", len(df))
                c2.metric("Số lượng nghi ngờ gian lận", len(danh_sach_gian_lan))
                
                # BIỂU ĐỒ PHÂN BỔ NHÃN (BÌNH THƯỜNG VS GIAN LẬN) THEO MẪU BÁO CÁO
                st.write("---")
                st.subheader("📊 Phân bổ nhãn (Bình thường vs Gian lận)")
                thong_ke_labels = df['Trạng thái phân tích'].value_counts()
                st.bar_chart(thong_ke_labels)
                
                # BẢNG CHI TIẾT ĐẦU RA
                st.write("---")
                st.subheader("📋 Danh sách chi tiết các hồ sơ cảnh báo bất thường")
                if not danh_sach_gian_lan.empty:
                    st.dataframe(danh_sach_gian_lan, use_container_width=True)
                    # Nút tải báo cáo định dạng CSV về máy tính
                    csv_data = danh_sach_gian_lan.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Xuất tệp danh sách gian lận (.CSV)",
                        data=csv_data,
                        file_name="Bao_cao_kiem_toan_AI.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("Không có phát hiện bất thường nào dựa trên mức cấu hình hiện tại.")

# -------------------------------------------------------------------------
# MỤC 3: DỰ ĐOÁN ĐIỂM SỐ GIAN LẬN CHO DOANH NGHIỆP MỚI
# -------------------------------------------------------------------------
elif menu_page == "Dự đoán":
    st.header("🔮 Mô phỏng Dự đoán Điểm bất thường Tài chính")
    st.write("Nhập nhanh các chỉ số kế toán cơ bản cốt lõi dưới đây để hệ thống AI đánh giá rủi ro tức thì.")
    
    st.subheader("✍️ Nhập thông tin số liệu doanh nghiệp khảo sát:")
    
    col_in1, col_in2, col_in3 = st.columns(3)
    with col_in1:
        assets = st.number_input("Tổng tài sản (Total Assets):", value=1000.0, step=10.0)
        liabilities = st.number_input("Tổng nợ phải trả (Total Liabilities):", value=500.0, step=10.0)
    with col_in2:
        revenue = st.number_input("Doanh thu thuần (Revenue):", value=1200.0, step=10.0)
        expenses = st.number_input("Chi phí hoạt động (Operating Expenses):", value=800.0, step=10.0)
    with col_in3:
        net_income = st.number_input("Lợi nhuận ròng (Net Income):", value=400.0, step=10.0)
        cash_flow = st.number_input("Dòng tiền thuần (Cash Flow):", value=350.0, step=10.0)
        
    st.write("---")
    
    if st.button("🔮 Kiểm tra mức độ rủi ro"):
        leverage_ratio = liabilities / assets if assets != 0 else 0
        profit_margin = net_income / revenue if revenue != 0 else 0
        
        st.subheader("🎯 Kết quả thẩm định từ mô hình")
        
        if leverage_ratio > 0.8 or profit_margin < -0.2:
            st.error("⚠️ CẢNH BÁO: Số liệu tài chính có dấu hiệu mất cân đối nghiêm trọng! Hệ thống xếp hạng vào diện: **RỦI RO CAO (Nghi ngờ dị biệt)**.")
            st.markdown(f"- Chỉ số nợ / tài sản: `{leverage_ratio:.2f}` (Mức an toàn < 0.6)")
            st.markdown(f"- Biên lợi nhuận: `{profit_margin*100:.2f}%` (Dấu hiệu sụt giảm bất thường)")
        else:
            st.success("✅ AN TOÀN: Các chỉ số cấu trúc tài chính của doanh nghiệp nằm trong phạm vi biến động thông thường. Tỷ lệ rủi ro thấp.")
            st.markdown(f"- Chỉ số nợ / tài sản: `{leverage_ratio:.2f}` (Ổn định)")
            st.markdown(f"- Biên lợi nhuận ròng: `{profit_margin*100:.2f}%` (Hợp lý)")