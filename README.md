# Customer Churn Prediction

## Project Overview

This project aims to predict customer churn using machine learning techniques. Customer churn refers to customers who discontinue a company's services. By analyzing customer behavior and service usage patterns, the model identifies factors that contribute to churn.

## Objective

* Analyze customer data.
* Identify factors influencing customer churn.
* Build predictive machine learning models.
* Provide business recommendations to improve customer retention.

## Dataset

* Dataset: Telco Customer Churn Dataset
* Total Records: 7043
* Features: Customer demographics, services, billing information, and churn status.

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn

## Exploratory Data Analysis

Key findings:

1. Month-to-month customers churn the most.
2. Customers with higher monthly charges are more likely to churn.
3. Customers with lower tenure are more likely to leave the company.

## Machine Learning Models

### Logistic Regression

Used as a baseline classification model.

### Random Forest Classifier

Achieved approximately 79.21% accuracy and provided feature importance analysis.

## Top Important Features

* TotalCharges
* Tenure
* MonthlyCharges
* Internet Service Type
* Contract Type
* Payment Method

## Business Recommendations

* Encourage long-term contracts.
* Offer retention plans for new customers.
* Provide discounts to high-paying customers.
* Improve onboarding experience.

## Conclusion

The project successfully identified important churn drivers and developed predictive models to support customer retention strategies.
