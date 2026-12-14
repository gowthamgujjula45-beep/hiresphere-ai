import pandas as pd
from itertools import product

jobs = [
    ("Python Developer", "Python Django SQL", "0 - 2 yrs"),
    ("Data Analyst", "Python SQL Excel Power BI", "1 - 3 yrs"),
    ("Machine Learning Engineer", "Python ML TensorFlow", "2 - 4 yrs"),
    ("Web Developer", "HTML CSS JavaScript React", "0 - 2 yrs"),
    ("Java Developer", "Java Spring SQL", "1 - 3 yrs"),
    ("AI Engineer", "Python NLP Deep Learning", "2 - 5 yrs"),
    ("Cloud Engineer", "AWS Azure Docker", "2 - 4 yrs"),
    ("Data Scientist", "Python Statistics Machine Learning", "1 - 4 yrs"),
    ("Frontend Developer", "HTML CSS React JavaScript", "0 - 2 yrs"),
    ("Business Analyst", "Excel SQL Communication", "1 - 3 yrs")
]

cities = ["Bengaluru", "Hyderabad", "Chennai", "Pune", "Mumbai"]

records = []

for (title, skills, experience), city in product(jobs, cities):
    records.append({
        "jobtitle": title,
        "joblocation_address": city,
        "skills": skills,
        "experience": experience
    })

df = pd.DataFrame(records)
df.to_csv("career_insights_data.csv", index=False)

print("Demo dataset created successfully!")
print("Total records:", len(df))
