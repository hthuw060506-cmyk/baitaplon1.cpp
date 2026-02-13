#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <cmath>
#include <string>
#include <algorithm>

using namespace std;

/* =========================================================
   HÀM SIGMOID
   - Hàm kích hoạt của Logistic Regression
   - Ánh xạ giá trị thực về khoảng (0, 1)
   - Kết quả được hiểu là xác suất dự đoán của mô hình
   ========================================================= */
double sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z));
}

/* =========================================================
   HÀM PREDICT
   - Tính giá trị tuyến tính z = w · x
   - Áp dụng hàm sigmoid để tạo đầu ra xác suất
   ========================================================= */
double predict(const vector<double>& x, const vector<double>& w) {
    double z = 0.0;
    for (int i = 0; i < x.size(); i++)
        z += x[i] * w[i];
    return sigmoid(z);
}

/* =========================================================
   HÀM HUẤN LUYỆN LOGISTIC REGRESSION
   - Sử dụng thuật toán Gradient Descent
   - Cập nhật vector trọng số nhằm tối thiểu hóa hàm mất mát
   ========================================================= */
void train_logistic(
    vector<vector<double>>& X, // tập dữ liệu huấn luyện
    vector<int>& y,             // nhãn tương ứng
    vector<double>& w,          // vector trọng số
    double lr,                  // tốc độ học
    int epochs                  // số vòng lặp huấn luyện
) {
    int n = X.size();   // số lượng mẫu
    int m = w.size();   // số lượng đặc trưng

    for (int e = 0; e < epochs; e++) {
        vector<double> grad(m, 0.0);

        for (int i = 0; i < n; i++) {
            double y_hat = predict(X[i], w);

            for (int j = 0; j < m; j++) {
                grad[j] += (y_hat - y[i]) * X[i][j];
            }
        }

        for (int j = 0; j < m; j++) {
            w[j] -= lr * grad[j] / n;
        }
    }
}

/* =========================================================
   HÀM MAIN
   - Thực hiện đọc dữ liệu, tiền xử lý, huấn luyện
   - Đánh giá mô hình trên tập huấn luyện
   ========================================================= */
int main() {

    // Mở tệp dữ liệu huấn luyện
    ifstream file("train.csv");
    if (!file.is_open()) {
        cout << "Khong mo duoc file train.csv\n";
        return 0;
    }

    string line;
    getline(file, line); // Bỏ qua dòng tiêu đề

    vector<vector<double>> X; // ma trận đặc trưng
    vector<int> y;            // vector nhãn
    vector<double> ages;      // dùng để tính tuổi trung bình

    /* =====================================================
       ĐỌC VÀ PHÂN TÁCH DỮ LIỆU CSV
       ===================================================== */
    while (getline(file, line)) {
        stringstream ss(line);
        string token;
        vector<string> cols;

        while (getline(ss, token, ',')) {
            cols.push_back(token);
        }

        if (cols.size() < 12) continue;

        int survived = stoi(cols[1]);
        int pclass = stoi(cols[2]);

        // Mã hóa giới tính
        double sex = (cols[4] == "male") ? 0.0 : 1.0;

        // Xử lý dữ liệu tuổi (có thể bị thiếu)
        double age = -1;
        if (!cols[5].empty()) {
            age = stod(cols[5]);
            ages.push_back(age);
        }

        double sibsp = stod(cols[6]);
        double parch = stod(cols[7]);
        double fare  = cols[9].empty() ? 0.0 : stod(cols[9]);

        // Mã hóa cảng lên tàu
        double embarked = 2.0;
        if (cols[11] == "C") embarked = 0.0;
        else if (cols[11] == "Q") embarked = 1.0;

        // Tạo vector đặc trưng (bao gồm hệ số bias)
        vector<double> features = {
            1.0,
            (double)pclass,
            sex,
            age,
            sibsp,
            parch,
            fare,
            embarked
        };

        X.push_back(features);
        y.push_back(survived);
    }

    file.close();

    /* =====================================================
       TIỀN XỬ LÝ DỮ LIỆU THIẾU
       - Thay thế giá trị tuổi bị thiếu bằng giá trị trung bình
       ===================================================== */
    double avg_age = 0.0;
    for (double a : ages) avg_age += a;
    avg_age /= ages.size();

    for (auto& row : X) {
        if (row[3] < 0)
            row[3] = avg_age;
    }

    /* =====================================================
       KHỞI TẠO THAM SỐ MÔ HÌNH
       ===================================================== */
    vector<double> w(X[0].size(), 0.0);

    /* =====================================================
       HUẤN LUYỆN MÔ HÌNH
       ===================================================== */
    train_logistic(X, y, w, 0.01, 3000);

    /* =====================================================
       ĐÁNH GIÁ MÔ HÌNH
       - Sử dụng độ chính xác (Accuracy)
       ===================================================== */
    int correct = 0;
    for (int i = 0; i < X.size(); i++) {
        int pred = (predict(X[i], w) >= 0.5) ? 1 : 0;
        if (pred == y[i]) correct++;
    }

    double accuracy = (double)correct / X.size();
    cout << "Accuracy: " << accuracy * 100 << "%\n";

    return 0;
}
