

\# Amazon Review Sentiment Analysis \& Business Intelligence System



An end-to-end customer feedback analytics and machine learning

system that transforms historical Amazon product reviews into

actionable business insights.



The project combines data collection, data cleaning, exploratory

data analysis, natural language processing, machine learning,

interactive dashboards and automated software testing.



\## Project Highlights



| Metric | Result |

|---|---:|

| Original reviews collected | 20,000 |

| Cleaned reviews | 19,864 |

| Product categories | 5 |

| NLP dataset size | 19,860 |

| TF-IDF features | 30,000 |

| Final model | Logistic Regression |

| Independent test reviews | 2,991 |

| Test accuracy | 77.50% |

| Macro F1-score | 74.61% |

| Macro ROC-AUC | 90.92% |

| Automated tests passed | 85/85 |

| Application verification | 22/22 |

| System verification | 20/20 |

| Maximum tested batch | 10,000 reviews |

| Batch processing time | 3.05 seconds |

| Single prediction time | 0.76 ms |



Performance measurements were obtained on the local development

computer and exclude browser upload and rendering time.



\## Business Problem



E-commerce platforms receive large volumes of customer reviews.

Manually analyzing these reviews is time-consuming and makes

identifying customer concerns and product improvement opportunities

difficult.



This project provides an automated solution for classifying

customer sentiment, exploring historical feedback and supporting

data-driven business decisions.



\## Project Objectives



\- Collect and process historical customer reviews.

\- Identify positive, neutral and negative sentiment.

\- Analyze customer feedback across product categories.

\- Identify potential product improvement opportunities.

\- Compare machine learning classification algorithms.

\- Develop an interactive business intelligence application.

\- Support individual and batch sentiment predictions.

\- Flag low-confidence predictions for manual assessment.

\- Validate application functionality and performance.



\## Technology Stack



| Technology | Purpose |

|---|---|

| Python | Application and analytical development |

| Pandas | Data manipulation and analysis |

| NumPy | Numerical computation |

| Google Sheets | Dataset management and auditing |

| Requests | Dataset collection |

| BeautifulSoup | HTML cleaning |

| Langdetect | Language identification |

| NLTK | Natural language processing |

| Scikit-learn | Machine learning |

| TF-IDF | Text feature extraction |

| Matplotlib | Statistical visualization |

| Seaborn | Exploratory visualization |

| Plotly | Interactive dashboards |

| Streamlit | Web application |

| Joblib | Model serialization |

| Pytest | Automated testing |

| Git and GitHub | Version control |



\## Dataset



Source: McAuley Lab Amazon Reviews 2023



https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023



The project collected a quota-based sample of 20,000 historical

reviews across five product categories.



| Category | Original Reviews |

|---|---:|

| Electronics | 4,000 |

| Home and Kitchen | 4,000 |

| All Beauty | 4,000 |

| Clothing, Shoes and Jewelry | 4,000 |

| Office Products | 4,000 |

| Total | 20,000 |



The original dataset was collected from the published research

dataset rather than directly scraping the live Amazon website.



\### Sentiment Labeling



| Rating | Sentiment |

|---|---|

| 1-2 stars | Negative |

| 3 stars | Neutral |

| 4-5 stars | Positive |



\### Cleaned Dataset Distribution



| Sentiment | Reviews |

|---|---:|

| Negative | 7,933 |

| Neutral | 3,981 |

| Positive | 7,950 |

| Total | 19,864 |



Rating-derived labels are proxy sentiment labels rather than

independently verified human annotations.



The quota-based sample is not representative of the actual

sentiment distribution across Amazon.



\## System Architecture



```mermaid

flowchart TD

&#x20;   A\[Amazon Reviews 2023 Dataset] --> B\[Data Collection]

&#x20;   B --> C\[Raw CSV and Google Sheets]

&#x20;   C --> D\[Metadata Enrichment]

&#x20;   D --> E\[Data Cleaning and Validation]

&#x20;   E --> F\[Exploratory Data Analysis]

&#x20;   E --> G\[NLP Preprocessing]

&#x20;   G --> H\[Product Independent Dataset Split]

&#x20;   H --> I\[TF-IDF Feature Engineering]

&#x20;   I --> J\[Machine Learning Training]

&#x20;   J --> K\[Model Selection]

&#x20;   K --> L\[Independent Test Evaluation]

&#x20;   L --> M\[Saved Model and Vectorizer]

&#x20;   M --> N\[Prediction Engine]

&#x20;   E --> O\[Business Analytics Engine]

&#x20;   N --> P\[Streamlit Application]

&#x20;   O --> P

&#x20;   L --> P

&#x20;   P --> Q\[Automated Testing]

&#x20;   Q --> R\[Performance Benchmarking]

```



\## Data Processing Pipeline



The data processing workflow includes:



\- Streaming dataset collection.

\- Duplicate review detection.

\- Product metadata enrichment.

\- Missing value assessment.

\- HTML and control character removal.

\- Whitespace normalization.

\- Language detection.

\- Invalid review filtering.

\- Rating-based sentiment labeling.

\- Review title and body integration.

\- Dataset integrity verification.



A total of 136 reviews were excluded during data cleaning,

resulting in 19,864 cleaned reviews.



\## Exploratory Data Analysis



The analytical workflow includes:



\- Sentiment distribution analysis.

\- Product category comparisons.

\- Rating distribution.

\- Review length analysis.

\- Verified purchase analysis.

\- Helpful vote analysis.

\- Historical review trends.

\- Product-level statistics.

\- Frequently occurring words and phrases.

\- Spearman correlation analysis.



The project generated 23 EDA tables and 18 EDA visualizations.



\## Natural Language Processing



The NLP pipeline transforms unstructured review text into

numerical features suitable for machine learning.



Key techniques include:



\- Text normalization.

\- Tokenization.

\- Stopword processing.

\- Negation preservation.

\- TF-IDF vectorization.

\- Product-independent dataset splitting.



The TF-IDF vectorizer contains 30,000 features.



The vectorizer is fitted using training data to avoid feature

engineering leakage from validation and test datasets.



\## Machine Learning Models



The following algorithms were evaluated:



1\. Dummy Classifier

2\. Multinomial Naive Bayes

3\. Complement Naive Bayes

4\. Logistic Regression

5\. Linear Support Vector Machine



Logistic Regression was selected as the final model based on

validation performance.



\## Final Model Evaluation



| Metric | Result |

|---|---:|

| Accuracy | 77.50% |

| Balanced accuracy | 75.26% |

| Macro precision | 74.52% |

| Macro recall | 75.26% |

| Macro F1-score | 74.61% |

| Weighted F1-score | 78.13% |

| Macro ROC-AUC | 90.92% |

| Macro average precision | 80.55% |



\### Class-wise Performance



| Sentiment | Precision | Recall | F1-score | Support |

|---|---:|---:|---:|---:|

| Negative | 84.17% | 77.25% | 80.56% | 1,266 |

| Neutral | 50.81% | 63.15% | 56.31% | 597 |

| Positive | 88.59% | 85.37% | 86.95% | 1,128 |



\### Confusion Matrix



!\[Confusion Matrix](reports/figures/model\_evaluation/01\_test\_confusion\_matrix.png)



\### ROC Curves



!\[ROC Curves](reports/figures/model\_evaluation/03\_roc\_curves.png)



\### Model Comparison



!\[Model Comparison](reports/figures/model\_training/01\_model\_comparison.png)



The final model correctly classified 2,318 of 2,991 independent

test reviews against rating-derived sentiment labels.



\## Streamlit Application



The application consists of eight interactive modules.



\### 1. Executive Overview



Provides business KPIs, sentiment distributions, category

comparisons and historical trends.



!\[Executive Overview](docs/screenshots/01\_executive\_overview.png)



\### 2. Single Prediction



Predicts sentiment for individual customer reviews and displays

class probabilities and confidence-based review flags.



!\[Single Prediction](docs/screenshots/02\_single\_prediction.png)



\### 3. Batch Prediction



Processes uploaded CSV files and supports prediction exports

and low-confidence review identification.



!\[Batch Prediction](docs/screenshots/03\_batch\_prediction.png)



\### 4. Business Analytics



Provides interactive category, sentiment, date and verified

purchase filters alongside product-level analysis.



!\[Business Analytics](docs/screenshots/04\_business\_analytics.png)



\### 5. Review Explorer



Supports searching, filtering and sorting historical reviews.



!\[Review Explorer](docs/screenshots/05\_review\_explorer.png)



\### 6. Model Performance



Displays classification metrics, confusion matrices, ROC curves,

category performance and error analysis.



!\[Model Performance](docs/screenshots/06\_model\_performance.png)



\### 7. Model Explainability



Displays important words and phrases associated with sentiment

classes using Logistic Regression coefficients.



!\[Model Explainability](docs/screenshots/07\_model\_explainability.png)



\### 8. About Project



Provides project methodology, technology stack and limitations.



!\[About Project](docs/screenshots/08\_about\_project.png)



\## Automated Testing



| Test Module | Passed |

|---|---:|

| Prediction Engine | 41/41 |

| Business Analytics | 32/32 |

| Streamlit Frontend | 12/12 |

| Total | 85/85 |



Additional verification:



\- Application verification: 22/22 passed.

\- Final system verification: 20/20 passed.

\- Failed automated tests: 0.

\- Skipped automated tests: 0.



\## Performance Benchmark



| Batch Size | Processing Time | Reviews/Second |

|---:|---:|---:|

| 100 | 0.037 seconds | 2,723 |

| 500 | 0.195 seconds | 2,563 |

| 1,000 | 0.369 seconds | 2,713 |

| 5,000 | 1.685 seconds | 2,967 |

| 10,000 | 3.050 seconds | 3,278 |



!\[Batch Processing Time](reports/figures/system\_testing/01\_batch\_processing\_time.png)



All benchmark reviews were successfully processed.



Processing success does not imply 100% classification accuracy.



\## Project Structure



```text

Amazon-Review-Sentiment-Analysis/

|

|-- .streamlit/

|   |-- config.toml

|

|-- config/

|-- docs/

|   |-- screenshots/

|   |-- sample\_data/

|   |-- INSTALLATION.md

|

|-- models/

|   |-- label\_mapping.json

|

|-- reports/

|   |-- eda\_tables/

|   |-- evaluation\_tables/

|   |-- figures/

|

|-- src/

|   |-- collect\_reviews.py

|   |-- enrich\_metadata.py

|   |-- clean\_reviews.py

|   |-- exploratory\_data\_analysis.py

|   |-- text\_preprocessing.py

|   |-- nlp\_feature\_engineering.py

|   |-- train\_models.py

|   |-- evaluate\_model.py

|   |-- prediction\_engine.py

|   |-- business\_analytics.py

|   |-- benchmark\_application.py

|   |-- verify\_system.py

|

|-- tests/

|-- app.py

|-- pytest.ini

|-- requirements.txt

|-- .gitignore

|-- README.md

```



\## Installation



Clone the repository:



```bash

git clone https://github.com/tushar27-code/Amazon-Review-Sentiment-Analysis.git

cd Amazon-Review-Sentiment-Analysis

```



Create a virtual environment:



```cmd

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

```



The public repository excludes original customer review datasets,

individual review reports and serialized model binaries.



These artifacts must be regenerated or restored before running

the complete application.



See \[Installation and Reproduction Guide](docs/INSTALLATION.md)

for the required workflow.



After restoring the required artifacts:



```cmd

python -m streamlit run app.py

```



Open:



http://localhost:8501



\## Running Tests



After restoring the required datasets and model artifacts:



```cmd

python -m pytest tests -v

```



\## Sample Data



A synthetic demonstration CSV is available at:



\[Sample Reviews](docs/sample\_data/sample\_reviews.csv)



It contains fictional review examples for testing the batch

prediction functionality.



\## Real-World Business Applications



\- Customer feedback monitoring.

\- Product quality assessment.

\- Customer complaint prioritization.

\- Product improvement planning.

\- Customer experience analytics.

\- E-commerce business intelligence.

\- Market research and feedback analysis.

\- Human-assisted sentiment review workflows.



\## Project Limitations



\- Historical quota-based data is not representative of all

&#x20; Amazon customers.

\- Rating-derived labels can disagree with textual sentiment.

\- Neutral and mixed sentiment are comparatively difficult

&#x20; to classify.

\- Explicit star-rating expressions in review text may make

&#x20; classification easier than on unrestricted customer feedback.

\- Product metadata coverage is incomplete.

\- Many products have relatively few sampled reviews.

\- Prediction probabilities are not fully calibrated.

\- The model requires monitoring and further validation before

&#x20; production deployment.

\- Benchmark performance depends on hardware and workload.

\- The sentiment label audit was AI-assisted and is not an

&#x20; independent human-annotated ground truth dataset.



\## Future Enhancements



\- Independently human-annotated sentiment datasets.

\- Aspect-based sentiment analysis.

\- Transformer-based language models.

\- Multilingual sentiment classification.

\- Probability calibration.

\- Automated data drift monitoring.

\- REST API integration.

\- Cloud deployment and continuous integration.



\## Author



\*\*Tushar Kumar\*\*



B.Tech - Computer Science and Engineering



GitHub: https://github.com/tushar27-code



\## Acknowledgements



McAuley Lab for publishing the Amazon Reviews 2023 dataset.



This project is an independent educational and portfolio

project and is not affiliated with Amazon.



