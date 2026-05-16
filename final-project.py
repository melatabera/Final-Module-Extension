import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt



pd.set_option('display.width', None)
# Dataset
salary_by_college = pd.read_csv('salaries-by-college-type.csv')

salary_by_college['Starting Median Salary'] = salary_by_college['Starting Median Salary'].replace(r'[\$,]', '', regex=True).astype(float)
salary_by_college['Mid-Career Median Salary'] = salary_by_college['Mid-Career Median Salary'].replace(r'[\$,]', '', regex=True).astype(float)

# Cleaning
top_unis_names = [
    "Princeton University",
    "Harvard University",
    "Dartmouth College",
    "Yale University",
    "University of Pennsylvania",
    "Cornell University",
    'Brown University',
    'Columbia University',
   'University of California, Berkeley',
    'University of Virginia (UVA)',
    'University of California at Los Angeles (UCLA)',
    'University of California, San Diego (UCSD)',
    'University of California, Davis',
    'University of Colorado - Boulder (UCB)',
    'University of California, Irvine (UCI)',
    'University of Illinois at Urbana-Champaign (UIUC)',
    'Texas A&M University',
    'Binghamton University',
    'University of Maryland, College Park',
    'University of California, Santa Barbara (UCSB)',
    'University of Texas (UT) - Austin',
    'University of Michigan',
    'Stony Brook University',
    'Rutgers University',
    'Purdue University',
    'University of Connecticut (UConn)',
    'University of Massachusetts (UMass) - Amherst',
    'University of Florida (UF)',
    'University of Wisconsin (UW) - Madison',
    'Louisiana State University (LSU)',
    'George Mason University',
    'University of Arizona',
    'Clemson University',
    'University of Georgia (UGA)',
    'Pennsylvania State University (PSU)',
    'University of Washington (UW)',
    'Michigan State University (MSU)',
    'San Diego State University (SDSU)',
    'Auburn University',
    'Washington State University (WSU)',
    'Iowa State University',
    'University of Delaware',
    'University of Minnesota',
    'Arizona State University (ASU)',
    'University of California, Santa Cruz (UCSC)',
    'Indiana University (IU), Bloomington',
    'University of Iowa (UI)',
    'Ohio State University (OSU)',
    'North Carolina State University (NCSU)',
    'Oregon State University (OSU)',
    'University of Utah',
    'University of Oklahoma',
    'University of Arkansas',
    'University of Vermont (UVM)',
    'University of Illinois at Chicago',
    'University of Kansas',
    'University of North Carolina at Chapel Hill (UNCH)',
    'University of Alabama, Tuscaloosa',
    'University of California, Riverside (UCR)',
    'University of Missouri - Columbia',
    'University of Nebraska',
    'Oklahoma State University',
    'University of Mississippi',
    'Colorado State University (CSU)',
    'University of Oregon',
    'University of Kentucky (UK)',
    'University of New Hampshire (UNH)',
    'University of Maryland Baltimore County (UMBC)',
    'University of Tennessee',
    'University of North Carolina at Charlotte (UNCC)',
    'Florida State University (FSU)',
    'University of Central Florida (UCF)',
    'University of South Carolina',
    'University of South Florida (USF)',
    'University of Alabama at Birmingham (UAB)',
    'Ohio University'
]

schools = salary_by_college[salary_by_college["School Name"].isin(top_unis_names)].copy()

sbd = (
    salary_by_college[
        (salary_by_college['School Type'] == 'State') & 
        (~salary_by_college['School Name'].isin(top_unis_names))
        ][['School Name', 'School Type', 'Starting Median Salary', 'Mid-Career Median Salary']])

all_schools = pd.concat([sbd, schools]).drop_duplicates(subset="School Name")
all_schools['School Type'] = all_schools['School Type'].replace('Party', 'State')

# K-means clustering


features = ['Starting Median Salary', 'Mid-Career Median Salary']
all_schools_features = all_schools[features].dropna()

scaler = StandardScaler() 
all_schools_scaled = scaler.fit_transform(all_schools_features)

k_range = range(2,11)
inertia, silo_scores = [], []

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42,n_init=10)
    labels = kmeans.fit_predict(all_schools_scaled)
    inertia.append(kmeans.inertia_)
    silo_scores.append(silhouette_score(all_schools_scaled, labels))

plt.figure(figsize=(9,6))
plt.plot(k_range, inertia, marker="o")
plt.title('Optimal K')
plt.xlabel('Numbers of Clusters (k)')
plt.ylabel('Inertia')
plt.xticks(k_range)
plt.show()

kmeans = KMeans(n_clusters = 3, random_state = 42, n_init=10)
all_schools['Cluster'] = kmeans.fit_predict(all_schools_scaled) + 1

features_2 = ['School Name', 'School Type','Starting Median Salary', 'Mid-Career Median Salary']

for k in sorted(all_schools['Cluster'].unique()):
    print(f'\n============= Cluster {k} =============')
    cluster_df = all_schools[all_schools['Cluster'] == k]
    print(cluster_df[features_2].round(2))




# Linear Regression
all_schools['School_Type_Encoded'] = LabelEncoder().fit_transform(all_schools["School Type"].fillna("Unkown"))

features_reg = ['Starting Median Salary', 'School_Type_Encoded']
X = all_schools[features_reg].dropna()
y = all_schools.loc[X.index, "Mid-Career Median Salary"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(f"R² Score: {r2_score(y_test, y_pred):.3f}")
print(f"RMSE: ${np.sqrt(mean_squared_error(y_test, y_pred)):,.0f}")

results = X_test.copy()
results["actual_mid_career"] = y_test.values
results["predicted_mid_career"] = y_pred
results["error"] = abs(results["actual_mid_career"] - results["predicted_mid_career"])

print(results.nlargest(5, "error")[["actual_mid_career", "predicted_mid_career", "error"]])

importance = model.feature_importances_
feature_labels = ["Starting Median Salary", "School Type"]

plt.figure(figsize=(8,5))
plt.barh(feature_labels, importance)
plt.xlabel("Importance")
plt.title("Feature Importance for Predicting Mid-Career Salary")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred, alpha=0.3)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], color="red", linewidth=2, label="Perfect Fit Line")

plt.xlabel("Actual Mid-Career Salary")
plt.ylabel("Predicted Mid-Career Salary")
plt.title("Predicted vs Actual Mid-Career Salary")
plt.tight_layout()
plt.show()
