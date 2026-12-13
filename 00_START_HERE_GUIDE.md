# 🎓 الدليل الشامل للمشروع | AIE323 Project 3: Student Academic Performance & Risk Analysis

هذا الدليل يشرح لك **بوضوح وترتيب** هيكل المشروع بالكامل، دور كل عضو، كيف ترتبط الملفات ببعضها، وكيفية تشغيل الأكواد والتطبيق بدون أي أخطاء.

---

## 1. فكرة المشروع ومسار العمل (Pipeline Architecture)

تهدف الدراسة إلى التنبؤ المبكر بأداء الطلاب (`G3` من 0 إلى 20) وتحديد الطلاب المعرضين لخطر الرسوب باستخدام بيانات **UCI Student Performance (`student-por.csv` — 649 طالباً، 33 عموداً)**.

لتجنب **تسرب البيانات (Data Leakage)**، يعتمد المشروع على مسارين متوازيين:
- **Track A (الإنذار المبكر — Early Warning):** التنبؤ من بداية الفصل **بدون** استخدام درجات منتصف العام (`G1`, `G2`).
- **Track B (متابعة منتصف العام — Mid-Term):** التنبؤ الدقيق **باستخدام** `G1` و`G2` والميزات المشتقة منهما.

```
Member 1 (EDA) ──▶ Member 2 (Preprocessing) ──┬──▶ Member 3 (Classification) ──┐
                                              ├──▶ Member 4 (Regression)     ──┼──▶ Member 6 (Streamlit App)
                                              └──▶ Member 5 (Clustering/FS)  ──┘
```

---

## 2. شرح المجلدات الـ 6 بالترتيب

| الترتيب | المجلد | المسؤولية | الملفات الرئيسية |
| :---: | :--- | :--- | :--- |
| **1** | `Member1_EDA/` | فهم البيانات والتحليل الاستكشافي | `01_Member1_Data_Understanding_EDA.ipynb` |
| **2** | `Member2_Preprocessing/` | التقسيم الطبقي (519/130) وهندسة الخصائص | `02_Member2_Preprocessing_Feature_Engineering.ipynb`, `processed/*.joblib` |
| **3** | `Member3_Classification/` | تصنيف المخاطر (3 فئات) والرسوب (ثنائي) | `03_Member3_Classification.ipynb`, `models/*.joblib` |
| **4** | `Member4_Regression/` | التنبؤ بالدرجة النهائية الرقمية (`G3`) | `AIE323-Final-Grade-Regression.ipynb`, `aie323_regression.py` |
| **5** | `Member5_Clustering_FeatureSelection/` | التجميع (Clustering) واختيار أهم الميزات | `AIE323-Clustering-Feature-Selection.ipynb`, `aie323_clustering_feature_selection.py` |
| **6** | `Member6_Deployment/` | واجهة ويب تفاعلية (Streamlit) تجمع كل النماذج | `app.py`, `inference.py`, `models/` |

---

## 3. ملخص النتائج النهائية (للمناقشة والتقرير)

- **Member 1 (EDA):** لا توجد قيم مفقودة أو تكرارات؛ توزيع المخاطر: `High Risk (<10): 15.4%`, `Medium Risk (10-13): 54.7%`, `Low Risk (>=14): 29.9%`.
- **Member 3 (Classification - Holdout 130 طالب):**
  - **Track A (3-Class):** `Hist Gradient Boosting` (`Accuracy = 47.7%`, `ROC-AUC = 0.677`) | **Binary Fail:** `Recall = 50%` عند عتبة `0.40`.
  - **Track B (3-Class):** `Logistic Regression` (`Accuracy = 80.0%`, `ROC-AUC = 0.950`) | **Binary Fail:** `Random Forest` (`Recall = 90%`, `ROC-AUC = 0.973`).
- **Member 4 (Regression - Holdout 130 طالب):**
  - **Track A:** `Gradient Boosting Regressor` (`MAE = 2.064`, `RMSE = 3.084`, `R² = 0.197`).
  - **Track B:** `Ridge Regression` (`MAE = 0.763`, `RMSE = 1.229`, `R² = 0.873`).
- **Member 5 (Clustering & Feature Selection):**
  - أفضل ميزات **Track A**: `Medu`, `failures`, `school_MS`, `higher_no`, `higher_yes`.
  - أفضل ميزات **Track B**: `G2`, `grade_mean`.
  - جودة التجميع (`K-Means, k=3`): أعلى `Silhouette = 0.234` في View 2، وأعلى تفسير لتباين الدرجات (`eta² = 0.404` train / `0.286` holdout) في View 3.

---

## 4. خطوات التشغيل السريعة (How to Run)

### أ) تشغيل بيئة العمل (مرة واحدة):
تأكد من تثبيت **Python 3.11+** ثم نفّذ من المجلد الرئيسي:
```bash
pip install -r requirements.txt
```
> `imbalanced-learn` مطلوب لمقارنة SMOTE في Member 3 (بدونه تُتخطى تلك الصفوف بصمت).

> **تنبيه هام:** النماذج المحفوظة (`.joblib`) مبنية بإصدار **`scikit-learn==1.9.1`**، لذا يُرجى الالتزام بنفس الإصدار لتجنب أخطاء التحميل.

### ب) تشغيل الدفاتر (Notebooks):
كل مجلد من `Member1` إلى `Member5` يحتوي على نسخة من `student-por.csv` بجانبه ليعمل بشكل مستقل (Standalone) في Jupyter أو VS Code أو Google Colab عبر **Run All**.

### ج) تشغيل تطبيق الويب (Member 6 Dashboard):
من المجلد الرئيسي للمشروع:
```bash
streamlit run Member6_Deployment/app.py
```

### د) ملفات إضافية في المجلد الرئيسي
- `LIMITATIONS_AND_FUTURE_WORK.md`: قسم القيود والتحسينات المستقبلية الموحد (للتقرير والعرض).
- `README.md`: النتائج النهائية وخطوات النشر.

---

## 5. ملاحظات هامة للمناقشة (FAQ)
1. **ما وضع عمود `absences` في المشروع؟**  
   `absences` مسجل كإجمالي سنوي بدون تواريخ، فقد يحتوي على غيابات حدثت بعد لحظة التنبؤ. لذلك **استبعده Member 4 (Regression) و Member 5 (Clustering)** التزاماً بحد التنبؤ الزمني، بينما **Member 3 (Classification) هو الوحيد الذي أبقاه في Track A** (`absences_capped`, `absences_log`، سقف `15.0`). للتحقق أعدنا تدريب نفس نموذج Track A بدونه (`Member3_Classification/absences_sensitivity.py`): الـ CV macro-F1 `0.582` مع الغياب و`0.581` بدونه، فالعمود لا يضيف قيمة حقيقية. أُبقي النموذج المنشور كما هو للحفاظ على النتائج المعتمدة، وذُكر الأمر كقيد في `LIMITATIONS_AND_FUTURE_WORK.md`.
2. **لماذا دقة Track A أقل من Track B؟**  
   لأن Track A لا يرى أي درجات سابقة (`G1`, `G2`) ويعتمد فقط على البيانات الديموغرافية والسلوكية للتدخل المبكر من أول يوم في الفصل.
