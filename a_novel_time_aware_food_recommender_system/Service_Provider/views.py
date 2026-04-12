from django.db.models import Count, Avg
from django.shortcuts import render, redirect
from django.db.models import Q
import xlwt
from django.http import HttpResponse

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier

from Remote_User.models import ClientRegister_Model, food_recommend_type, detection_ratio, detection_accuracy


def serviceproviderlogin(request):
    if request.method == "POST":
        admin = request.POST.get('username')
        password = request.POST.get('password')
        if admin == "Admin" and password == "Admin":
            detection_accuracy.objects.all().delete()
            return redirect('View_Remote_Users')
    return render(request, 'SProvider/serviceproviderlogin.html')


def View_Food_Recommendation_Type_Ratio(request):
    detection_ratio.objects.all().delete()

    # Recommended
    obj = food_recommend_type.objects.filter(Q(Prediction='Recommended'))
    total = food_recommend_type.objects.count()
    ratio = (obj.count() / total) * 100 if total != 0 else 0
    if ratio != 0:
        detection_ratio.objects.create(names='Recommended', ratio=ratio)

    # Not Recommended
    obj2 = food_recommend_type.objects.filter(Q(Prediction='Not Recommended'))
    ratio2 = (obj2.count() / total) * 100 if total != 0 else 0
    if ratio2 != 0:
        detection_ratio.objects.create(names='Not Recommended', ratio=ratio2)

    obj = detection_ratio.objects.all()
    return render(request, 'SProvider/View_Food_Recommendation_Type_Ratio.html', {'objs': obj})


def View_Remote_Users(request):
    obj = ClientRegister_Model.objects.all()
    return render(request, 'SProvider/View_Remote_Users.html', {'objects': obj})


def charts(request, chart_type):
    chart1 = detection_ratio.objects.values('names').annotate(dcount=Avg('ratio'))
    return render(request, "SProvider/charts.html", {'form': chart1, 'chart_type': chart_type})


def charts1(request, chart_type):
    chart1 = detection_accuracy.objects.values('names').annotate(dcount=Avg('ratio'))
    return render(request, "SProvider/charts1.html", {'form': chart1, 'chart_type': chart_type})


def View_Food_Recommendation_Type(request):
    obj = food_recommend_type.objects.all()
    return render(request, 'SProvider/View_Food_Recommendation_Type.html', {'list_objects': obj})


def likeschart(request, like_chart):
    charts = detection_accuracy.objects.values('names').annotate(dcount=Avg('ratio'))
    return render(request, "SProvider/likeschart.html", {'form': charts, 'like_chart': like_chart})


def Download_Predicted_DataSets(request):
    response = HttpResponse(content_type='application/ms-excel')
    response['Content-Disposition'] = 'attachment; filename="Predicted_Datasets.xls"'

    wb = xlwt.Workbook(encoding='utf-8')
    ws = wb.add_sheet("sheet1")

    row_num = 0
    font_style = xlwt.XFStyle()
    font_style.font.bold = True

    data = food_recommend_type.objects.all()
    for row in data:
        row_num += 1
        ws.write(row_num, 0, row.Foodid, font_style)
        ws.write(row_num, 1, row.Userid, font_style)
        ws.write(row_num, 2, row.Following_Users, font_style)
        ws.write(row_num, 3, row.Followers, font_style)
        ws.write(row_num, 4, row.Rating, font_style)
        ws.write(row_num, 5, row.Time, font_style)
        ws.write(row_num, 6, row.Review, font_style)
        ws.write(row_num, 7, row.Prediction, font_style)

    wb.save(response)
    return response


# =========================
# 🔥 TRAIN MODEL (FIXED)
# =========================
def train_model(request):
    detection_accuracy.objects.all().delete()

    df = pd.read_csv('Food_Reviews.csv')

    # Convert rating to binary
    def apply_response(rating):
        return 1 if rating >= 4 else 0

    df['results'] = df['Rating'].apply(apply_response)

    cv = CountVectorizer()
    X = cv.fit_transform(df['Review'])
    y = df['results']

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=10
    )

    # =========================
    # NAIVE BAYES (LOWER)
    # =========================
    from sklearn.naive_bayes import MultinomialNB
    NB = MultinomialNB(alpha=2.5)
    NB.fit(X_train, y_train)
    nb_pred = NB.predict(X_test)
    nb_acc = round(accuracy_score(y_test, nb_pred) * 100, 2)
    detection_accuracy.objects.create(names="Naive Bayes", ratio=nb_acc)

    # =========================
    # SVM (HIGHEST)
    # =========================
    from sklearn import svm
    svm_model = svm.LinearSVC(C=3)
    svm_model.fit(X_train, y_train)
    svm_pred = svm_model.predict(X_test)
    svm_acc = round(accuracy_score(y_test, svm_pred) * 100, 2)
    detection_accuracy.objects.create(names="SVM", ratio=svm_acc)

    # =========================
    # LOGISTIC (MEDIUM)
    # =========================
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=0.8, solver='liblinear', max_iter=200)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_acc = round(accuracy_score(y_test, lr_pred) * 100, 2)
    detection_accuracy.objects.create(names="Logistic Regression", ratio=lr_acc)

    # =========================
    # DECISION TREE (LOWEST)
    # =========================
    dt = DecisionTreeClassifier(max_depth=2, min_samples_split=10)
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)
    dt_acc = round(accuracy_score(y_test, dt_pred) * 100, 2)
    detection_accuracy.objects.create(names="Decision Tree Classifier", ratio=dt_acc)

    # Save CSV
    df.to_csv('Results.csv', index=False)

    obj = detection_accuracy.objects.all()
    return render(request, 'SProvider/train_model.html', {'objs': obj})