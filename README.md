# AI Impact on Jobs by 2030 – Data Analysis Project

##  Problem Statement
With the rapid growth of Artificial Intelligence, organizations and governments need to understand 
which job sectors are most vulnerable to AI-driven disruption by 2030.  
This project analyzes key factors influencing job impact scores to support workforce planning 
and policy decisions.

---

##  Dataset Description
The dataset contains information on various job roles, AI exposure levels, automation risk, 
and a target variable **Job_Impact_Score** indicating the level of AI impact on jobs.

---

##  Tools & Libraries Used
- Python
- Pandas
- NumPy
- Matplotlib

---

##  Analysis Workflow
1. **Data Understanding**
   - Dataset shape, columns, data types
2. **Data Cleaning**
   - Missing values handled by row removal
3. **Outlier Detection**
   - IQR method applied on numerical features
4. **Feature Encoding**
   - Categorical variables encoded using label encoding
5. **Exploratory Data Analysis**
   - Distribution plots
   - Box plots for outlier analysis
   - Correlation matrix
   - Category vs Target analysis

---

##  Key Insights
- Certain job categories show consistently higher Job Impact Scores, indicating higher AI exposure.
- Strong correlations exist between automation-related features and Job Impact Score.
- Outliers are present in numerical variables, suggesting extreme cases of AI disruption.
- Categorical job attributes significantly influence AI impact levels.

---

##  Business Recommendations
- High-risk job roles should be prioritized for reskilling and upskilling programs.
- Policymakers should focus on sectors with extreme Job Impact Scores for workforce transition planning.
- Organizations can use these insights to prepare AI adoption strategies responsibly.

---

##  Project Structure

AI-Impact-on-Jobs-Analysis/
│
├── Data/
│ └── AI_Impact_on_Jobs_2030.csv
├── analysis.py
├── README.md
└── requirements.txt


---

## 🚀 Future Improvements
- Add dashboard using Power BI / Tableau
- Apply clustering to group jobs by AI risk
- Predict Job Impact Score using machine learning models
