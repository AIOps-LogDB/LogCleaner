import copy
import pickle
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, OPTICS
from sklearn.feature_selection import mutual_info_classif
from sklearn.feature_extraction.text import TfidfVectorizer
from single_case_analyze import clear, origin
from scipy.sparse import csgraph

quantitative_file = f'../data/BGL/quantitative_01.pickle'
mutual_info_classif_file = f'../data/BGL/mutual_info_classif_result_01.txt'
appear_graph_file = f'../data/BGL/appear_graph_01.pickle'
struct_log = f'../data/BGL/BGL.npz'  # The benchmark dataset

template_normal_num = {}
template_abnormal_num = {}
total_normal_num = 0
total_abnormal_num = 0
all_templates = set()
data = np.load(struct_log, allow_pickle=True)
x_data = data['x_data']
y_data = data['y_data']
for i in range(len(x_data)):
    all_templates.update(x_data[i])
    if y_data[i] == 1:
        total_abnormal_num += 1
        for template in set(x_data[i]):
            if template not in template_abnormal_num:
                template_abnormal_num[template] = 0
            template_abnormal_num[template] += 1
    else:
        total_normal_num += 1
        for template in set(x_data[i]):
            if template not in template_normal_num:
                template_normal_num[template] = 0
            template_normal_num[template] += 1
for template in all_templates:
    if template not in template_abnormal_num:
        template_abnormal_num[template] = 0
    if template not in template_normal_num:
        template_normal_num[template] = 0
all_templates = sorted(list(all_templates))
original_template_num = len(all_templates)

print("origin:", (1 - len(all_templates) / original_template_num) * 100)
print("LR:", origin("LR"))
print("DecisionTree:", origin("DecisionTree"))
print("IsolationForest:", origin("IsolationForest"))
print("SVM:", origin("SVM"))

# TF-IDF
documents = [' '.join(data) for data in x_data]
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(documents)
# Get feature names
try:
    feature_names = vectorizer.get_feature_names_out()
except AttributeError:
    # For scikit-learn versions before 0.22
    feature_names = vectorizer.get_feature_names()
tf_idf_threshold = 0.1
# 找到低于阈值的 attribute
low_frequency_attributes = [feature_names[i] for i, tfidf_value in enumerate(tfidf_matrix.sum(axis=0).A1) if
                            tfidf_value < tf_idf_threshold]

for template in low_frequency_attributes:
    all_templates.remove(template.title())
print("TF-IDF:", (1 - len(all_templates) / original_template_num) * 100)
print("LR:", clear("LR", all_templates))
print("DecisionTree:", clear("DecisionTree", all_templates))
print("IsolationForest:", clear("IsolationForest", all_templates))
print("SVM:", clear("SVM", all_templates))

index_template_map = {}
template_index_map = {}
for i in range(len(all_templates)):
    template = all_templates[i]
    template_index_map[template] = i
    index_template_map[i] = template

quantitative_result = np.zeros((len(x_data), len(all_templates)))
for i in range(len(x_data)):
    for template in x_data[i][:]:
        if template not in all_templates:
            x_data[i].remove(template)
    log_counter = Counter(x_data[i])
    for key in log_counter:
        quantitative_result[i][template_index_map[key]] = 1

with open(quantitative_file, 'wb') as file:
    pickle.dump(quantitative_result, file)

fw = open(mutual_info_classif_file, "w")
with open(quantitative_file, 'rb') as f:
    quantitative_result = pickle.load(f)
    res = mutual_info_classif(quantitative_result, y_data)
    for i in range(len(res)):
        fw.write(index_template_map[i] + ":" + str(res[i]) + "\n")
fw.close()

origin_all_templates = all_templates[:]
origin_x_data = copy.deepcopy(x_data)
result_w = open(f"../data/BGL/parameter_mutual_info_result.txt", "w")
mutual_info_threshold_list = [0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050]
for mutual_info_threshold in mutual_info_threshold_list:
    all_templates = origin_all_templates[:]
    x_data = copy.deepcopy(origin_x_data)

    result_w.write(f"mutual_info_threshold: {mutual_info_threshold}\n")
    template_mutual_info_map = {}
    for line in open(mutual_info_classif_file, "r"):
        template = line.split(":")[0]
        template_mutual_info_map[template] = float(line.split(":")[1])
        if float(line.split(":")[1]) <= mutual_info_threshold:
            if template in all_templates:
                all_templates.remove(template)
    result_w.write(f"mutual-info: {(1 - len(all_templates) / original_template_num) * 100}\n")
    result_w.write(f"LR: {clear('LR', all_templates)}\n")
    result_w.write(f"DecisionTree: {clear('DecisionTree', all_templates)}\n")
    result_w.write(f"IsolationForest: {clear('IsolationForest', all_templates)}\n")
    result_w.write(f"SVM: {clear('SVM', all_templates)}\n")

    index_template_map = {}
    template_index_map = {}
    for i in range(len(all_templates)):
        template = all_templates[i]
        template_index_map[template] = i
        index_template_map[i] = template

    appear_graph = np.zeros((len(all_templates), len(all_templates)))
    for i in range(len(x_data)):
        for template in x_data[i][:]:
            if template not in all_templates:
                x_data[i].remove(template)
        log_counter = Counter(x_data[i])
        for template1 in log_counter:
            for template2 in log_counter:
                appear_graph[template_index_map[template1]][template_index_map[template2]] += 1

    with open(appear_graph_file, 'wb') as file:
        pickle.dump(appear_graph, file)

    samples = 2
    with open(appear_graph_file, 'rb') as f:
        appear_graph = pickle.load(f)
        optics_model = OPTICS(min_samples=samples, metric="cosine", xi=0.05, algorithm="brute")
        cluster_input = np.array(appear_graph)
        optics_model.fit(cluster_input)
        labels = optics_model.labels_

        # 获取每个类的中心点
        unique_labels = set(labels)
        cluster_centers = []
        cluster_centers_index = []
        for k in unique_labels:
            if k == -1:
                cluster_points = cluster_input[labels == k]
                all_original_index = np.where(labels == k)[0]
                cluster_centers.extend(cluster_input[all_original_index])
                cluster_centers_index.extend(all_original_index)
            else:
                cluster_points = cluster_input[labels == k]
                all_original_index = np.where(labels == k)[0]
                max_index = all_original_index[0]
                max_mutual_info = template_mutual_info_map[index_template_map[max_index]]
                for index in all_original_index:
                    mutual_info = template_mutual_info_map[index_template_map[index]]
                    if mutual_info > max_mutual_info:
                        max_mutual_info = mutual_info
                        max_index = index
                cluster_center = cluster_input[max_index]  # 获取最后一列最大的数据点
                cluster_centers.append(cluster_center)
                cluster_centers_index.append(max_index)

    remain_template = []
    for index in cluster_centers_index:
        remain_template.append(index_template_map[index])

    result_w.write(f"reduction: {(1 - len(remain_template) / original_template_num) * 100}\n")
    result_w.write(f"LR: {clear('LR', remain_template)}\n")
    result_w.write(f"DecisionTree: {clear('DecisionTree', remain_template)}\n")
    result_w.write(f"IsolationForest: {clear('IsolationForest', remain_template)}\n")
    result_w.write(f"SVM: {clear('SVM', remain_template)}\n")
    result_w.flush()

result_w.close()
