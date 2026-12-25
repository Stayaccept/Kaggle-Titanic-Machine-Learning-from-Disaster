<h1 align="center">Titanic · 从一张船票到生还预测</h1>

<p align="center">用 891 名乘客的记录训练随机森林，预测另外 418 名乘客是否生还。</p>

<p align="center">
  <a href="Titanic%201.0.ipynb"><strong>阅读 Notebook</strong></a>　·
  <a href="Data/train.csv">查看训练数据</a>　·
  <a href="https://www.kaggle.com/c/titanic">Kaggle 竞赛</a>
</p>

这份 2019 年的 Notebook 记录了 Kaggle *Titanic: Machine Learning from Disaster* 的一次完整实验。随机森林在公开榜上的准确率达到 **0.81339**，前一次提交为 0.79425。

![Stayaccept 在 Kaggle Titanic 公开榜上的历史提交截图，准确率从 0.79425 提升到 0.81339](Data/image.png)

## 一张船票能告诉模型什么？

看[训练集](Data/train.csv)里的第一条乘客记录，票号是 `A/5 21171`。去掉斜杠和纯数字部分，留下前缀 `A5`。再看这位乘客的姓名和同行亲属，就能读懂特征表里的几列。

| 原始记录 | 处理方法 | 第一位乘客的特征 |
| --- | --- | --- |
| 票号 `A/5 21171` | 提取前缀，再做独热编码 | `Ticket_A5 = 1` |
| 姓名中的 `Mr.` | 提取称谓，合并少见称谓 | `Title_Mr = 1` |
| `SibSp = 1`、`Parch = 0` | 同行亲属数加上本人，按家庭人数分组 | `Family = 2`，`Median = 1` |
| 船舱号缺失 | 用 `U` 表示未知甲板 | `Cabin_U = 1` |

填补缺失年龄时，先在训练集中找出性别、舱位等级和称谓都相同的乘客，再取他们的年龄中位数。缺失票价用训练集均值填补，缺失的登船港口填最常见的 `S`。

## 从 67 列特征到最终提交

我先用随机森林筛出 13 列特征，比较逻辑回归、随机森林和梯度提升树。最后回到全部 67 列特征，对随机森林做五折网格搜索。Notebook 里保存的最佳交叉验证准确率约为 **0.83838**，公开榜则按[测试集](Data/test.csv)上的提交结果计分。

<details>
<summary>在本地重跑这份 2019 年的 Notebook</summary>

原文件记录的内核为 Python 3.7.0，未锁定依赖版本。用 Jupyter 打开仓库根目录下的 `Titanic 1.0.ipynb`，需要 NumPy、pandas、seaborn、Matplotlib 和 scikit-learn。开头还导入了未使用的 `XGBClassifier`，可移除该导入。

1. 将数据目录从 `./Titanic_data/` 改成 `./Data/`。检查测试集缺失值时，把 `Test Null` 下方的语句改为 `print(Test.isnull().sum())`。
2. 新版 scikit-learn 可用 `from sklearn.ensemble import GradientBoostingClassifier`，并从 `max_features` 的候选值里移除 `'auto'`。新版 pandas 可用 `pd.concat([Train, Test])` 替换 `Train.append(Test)`，将单列的 `fillna(..., inplace=True)` 改为赋值写回。
3. 跳过含 `clf.fit(Train,Y)` 的旧单元格，`Y` 未定义。继续执行下面的训练集切分和使用 `target` 的训练单元格。
4. 最后一个代码单元格生成包含 `PassengerId` 和 `Survived` 的表。原文件注释了写盘语句，可直接执行 `csv.to_csv("Titanic_ans.csv", index=False)`。

最终网格搜索没有固定随机种子。重新训练的结果可能与历史记录不同。

</details>

## 参考

特征工程主要参考了 Ahmed Besbes 的 [How to score 0.8134 in Titanic Kaggle Challenge](https://github.com/ahmedbesbes/How-to-score-0.8134-in-Titanic-Kaggle-Challenge)。
