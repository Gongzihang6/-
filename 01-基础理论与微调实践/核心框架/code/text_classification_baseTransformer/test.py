from src import data

ag_news = data.load_ag_news()
# 随机打印10条训练数据
print("\n--- 随机打印10条训练数据 ---")
for i in range(10):
    print(ag_news["train"][i])

