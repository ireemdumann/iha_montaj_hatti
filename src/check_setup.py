import pandas as pd
import pulp

tasks = pd.read_csv("data/tasks.csv")
print(tasks)
print("İş sayısı:", len(tasks))
print("Toplam iş süresi (dk):", tasks["sure_dk"].sum())
print("Kullanılabilir çözücüler:", pulp.listSolvers(onlyAvailable=True))