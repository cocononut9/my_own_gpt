import gensim.downloader
from numpy.linalg import norm
import numpy as np


model = gensim.downloader.load("glove-wiki-gigaword-50")

E_queen = model["tower"]
E_king = model["king"]
E_woman = model["woman"]
E_man = model["man"]
v = E_king + E_woman - E_man
print(model.most_similar(positive=["king", "woman"], negative=["man"], topn=10))

cos = np.dot(v, E_queen) / (norm(v) * norm(E_queen))
print("cosine(v, queen) =", float(cos))
