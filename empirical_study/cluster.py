#!/usr/bin/env python
# -*- coding: utf-8 -*-
import copy
import numpy as np

from sklearn.cluster import DBSCAN, KMeans
import sys

sys.path.append('../')
import concurrent.futures
from loglizer.models import *
from loglizer import dataloader, preprocessing
from sklearnex import patch_sklearn, unpatch_sklearn

patch_sklearn()

dataset = sys.argv[1]
train_ratio = float(sys.argv[2])

run_models = ['SVM', 'PCA', 'LR', 'DecisionTree', 'IsolationForest']
struct_log = f'../data/{dataset}/{dataset}.npz'  # The benchmark dataset

precision_down_ratio = 0.02
recall_down_ratio = 0.02
f1_down_ratio = 0.02

all_templates = set()
data = np.load(struct_log, allow_pickle=True)
x_data = data['x_data']
for i in range(len(x_data)):
    all_templates.update(x_data[i])
all_templates = sorted(list(all_templates))

result_file = open(f"../result/{dataset}.txt", "w")


def get_model_res(_model, x_tr, y_train, x_te, y_test):
    model = None
    feature_extractor = None
    if _model == 'PCA':
        feature_extractor = preprocessing.FeatureExtractor()
        x_train = feature_extractor.fit_transform(x_tr, term_weighting='tf-idf',
                                                  normalization='zero-mean')
        model = PCA()
        model.fit(x_train)

    elif _model == 'InvariantsMiner':
        feature_extractor = preprocessing.FeatureExtractor()
        x_train = feature_extractor.fit_transform(x_tr)
        model = InvariantsMiner(epsilon=0.5)
        model.fit(x_train)

    elif _model == 'LogClustering':
        feature_extractor = preprocessing.FeatureExtractor()
        x_train = feature_extractor.fit_transform(x_tr, term_weighting='tf-idf')
        model = LogClustering(max_dist=0.3, anomaly_threshold=0.3)
        model.fit(x_train[y_train == 0, :])  # Use only normal samples for training

    elif _model == 'IsolationForest':
        feature_extractor = preprocessing.FeatureExtractor()
        x_train = feature_extractor.fit_transform(x_tr)
        model = IsolationForest(random_state=2019, max_samples=0.9999, contamination=0.03,
                                n_jobs=4)
        model.fit(x_train)

    elif _model == 'LR':
        feature_extractor = preprocessing.FeatureExtractor()
        x_train = feature_extractor.fit_transform(x_tr, term_weighting='tf-idf')
        model = LR()
        model.fit(x_train, y_train)

    elif _model == 'SVM':
        feature_extractor = preprocessing.FeatureExtractor()
        x_train = feature_extractor.fit_transform(x_tr, term_weighting='tf-idf')
        model = SVM()
        model.fit(x_train, y_train)

    elif _model == 'DecisionTree':
        feature_extractor = preprocessing.FeatureExtractor()
        x_train = feature_extractor.fit_transform(x_tr, term_weighting='tf-idf')
        model = DecisionTree()
        model.fit(x_train, y_train)

    x_test = feature_extractor.transform(x_te)
    precision, recall, f1 = model.evaluate(x_test, y_test)
    return precision, recall, f1


def clear(_model):
    log_writer = open(f"./{_model}_{dataset}.log", "w")
    log_reader = open(f"./logs/{_model}_{dataset}.log")
    lines = log_reader.readlines()
    original_precision = float(lines[0].split(",")[0].split("[")[1])
    original_recall = float(lines[0].split(",")[1])
    original_f1 = float(lines[0].split(",")[-1].split("]")[0])
    max_precision, max_recall, max_f1 = original_precision, original_recall, original_f1
    log_writer.write(str([max_precision, max_recall, max_f1]) + "\n")
    log_writer.flush()
    precision_recall_f1_list = [[0, 0, 0]]
    for i in range(1, len(lines)):
        line = lines[i]
        if "E" in line:
            precision = float(line.split(",")[0].split("[")[1])
            recall = float(line.split(",")[1])
            f1 = float(line.split(",")[1].split("]")[0])
            precision_recall_f1_list.append([precision, recall, f1])
    y_pred = KMeans(n_clusters=2).fit_predict(precision_recall_f1_list)
    model_templates = []
    useless_cluster = y_pred[0]
    for i in range(1, len(y_pred)):
        if y_pred[i] != useless_cluster:
            model_templates.append(all_templates[i - 1])

    (original_x_tr, y_train), (original_x_te, y_test) = dataloader.load_npz(struct_log,
                                                                            train_ratio=train_ratio,
                                                                            split_type='uniform')
    model_anti_template = []
    model_important_template = []
    while True:
        log_writer.write(str(len(model_templates)) + "\n")
        log_writer.flush()
        can_find_next = False
        for template in model_templates[:]:
            if template in model_important_template:
                continue
            model_templates.remove(template)
            x_tr = copy.deepcopy(original_x_tr)
            x_te = copy.deepcopy(original_x_te)
            for i in range(len(x_tr)):
                for item in x_tr[i][:]:
                    if item not in model_templates:
                        x_tr[i].remove(item)
            for i in range(len(x_te)):
                for item in x_te[i][:]:
                    if item not in model_templates:
                        x_te[i].remove(item)
            precision, recall, f1 = get_model_res(_model, x_tr, y_train, x_te, y_test)
            log_writer.write(str([precision, recall, f1]) + "\n")
            log_writer.flush()
            if f1 < (1 - f1_down_ratio) * max_f1:
                # important template and add it back
                model_templates.append(template)
                model_important_template.append(template)
            else:
                if max_f1 < f1:
                    max_precision = precision
                    max_recall = recall
                    max_f1 = f1
                    model_anti_template.append(template)
                can_find_next = True
                break
        if not can_find_next:
            break
    result_file.write(_model + "\n")
    result_file.write("template:" + str(model_templates) + "\n")
    result_file.write("max_precision:" + str(max_precision) + "\n")
    result_file.write("max_recall:" + str(max_recall) + "\n")
    result_file.write("max_f1:" + str(max_f1) + "\n")
    result_file.write("improve_precision:" + str(max_precision / original_precision - 1) + "\n")
    result_file.write("improve_recall:" + str(max_recall / original_recall - 1) + "\n")
    result_file.write("improve_f1:" + str(max_f1 / original_f1 - 1) + "\n")
    result_file.write("anti_template:" + str(model_anti_template) + "\n")
    result_file.flush()
    log_writer.close()


with concurrent.futures.ProcessPoolExecutor(max_workers=20) as executor:
    executor.map(clear, run_models)