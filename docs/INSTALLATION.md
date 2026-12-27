

\# Installation and Reproduction Guide



\## 1. Development Environment



The project was developed and tested on Windows using:



\- Python 3.14.7

\- Python virtual environment

\- Pytest 9.2.0

\- Streamlit

\- Git



Package versions are recorded in requirements.txt.



\## 2. Environment Setup



```cmd

python -m venv venv

venv\\Scripts\\activate

python -m pip install --upgrade pip

pip install -r requirements.txt

```



\## 3. Create Required Directories



```cmd

mkdir data\\raw

mkdir data\\processed

mkdir data\\processed\\nlp

mkdir models

mkdir reports

mkdir logs

mkdir exports

```



Existing directories do not need to be recreated.



\## 4. Data Collection



```cmd

python src\\test\_dataset\_connection.py

python src\\collect\_reviews.py

python src\\verify\_dataset.py

```



The collection script uses the published Amazon Reviews 2023

dataset and the settings in config/data\_collection.json.



An internet connection is required.



\## 5. Metadata Enrichment and Data Cleaning



```cmd

python src\\test\_metadata\_connection.py

python src\\enrich\_metadata.py

python src\\clean\_reviews.py

python src\\verify\_cleaned\_dataset.py

```



Metadata enrichment may require significant network transfer

and processing time.



\## 6. Sentiment Label Audit (Optional)



```cmd

python src\\create\_sentiment\_audit.py

```



Complete the generated audit file with sentiment annotations

and save it as:



reports/sentiment\_label\_audit\_completed.csv



Then execute:



```cmd

python src\\evaluate\_sentiment\_audit.py

```



The original audit annotations are not distributed publicly.

Recreated annotations may produce different agreement results.



\## 7. Exploratory Data Analysis



```cmd

python src\\exploratory\_data\_analysis.py

```



\## 8. NLP and Feature Engineering



```cmd

python src\\nlp\_feature\_engineering.py

python src\\verify\_nlp\_features.py

```



Install any required NLTK resources if requested by the

preprocessing script.



\## 9. Machine Learning Training



```cmd

python src\\train\_models.py

python src\\verify\_trained\_models.py

```



\## 10. Independent Model Evaluation



```cmd

python src\\evaluate\_model.py

python src\\verify\_final\_evaluation.py

```



\## 11. Required Application Artifacts



The application requires generated artifacts including:



\- data/processed/amazon\_reviews\_cleaned.csv

\- models/best\_sentiment\_model.joblib

\- models/tfidf\_vectorizer.joblib

\- models/label\_mapping.json

\- reports/model\_training\_summary.json

\- reports/final\_evaluation\_summary.json

\- reports/model\_comparison.csv

\- reports/evaluation\_tables/

\- reports/figures/model\_evaluation/



Individual review-level evaluation reports must also be

regenerated for the complete error analysis module.



\## 12. Launch Application



```cmd

python -m streamlit run app.py

```



Open http://localhost:8501 in your browser.



\## 13. Application Verification



```cmd

python src\\verify\_application.py

```



\## 14. Automated System Testing



```cmd

python -m pytest tests -v --junitxml=reports\\system\_test\_results.xml

```



\## 15. Performance Benchmarking



```cmd

python src\\benchmark\_application.py

```



\## 16. Final System Verification



```cmd

python src\\verify\_system.py

```



\## 17. Demonstration Dataset



Use docs/sample\_data/sample\_reviews.csv to test batch

sentiment predictions after restoring the application artifacts.



\## 18. Reproducibility Notes



Exact results depend on the dataset version, collection order,

package versions, random seeds and computing environment.



Some verification scripts contain expected counts from the

original development dataset. If upstream data changes, these

checks may require investigation and documented updates.



The original development run passed 85 automated tests,

22 application verification checks and 20 system checks.



The complete workflow has been tested in the original local

development environment. A fresh-clone reproduction has not

yet been independently verified.



Only load serialized model files from trusted sources.



Review the source dataset's usage and redistribution terms

before distributing original review records or derived artifacts.



