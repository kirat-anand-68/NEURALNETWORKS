from tensorflow.keras.preprocessing.text import one_hot
sent=[
    'the glass of milk',
    'the glass of juice',
    'the cup of tea',
    'I am a good boy',
    'I am a good developer',
    'understand the meaning of words',
    'your videos are good',
]

# defin the ocabulory size
voc_size=10000
one_hot_rep=[one_hot(words,voc_size) for words in sent]
print(one_hot_rep)

from keras.layers import Embedding
from keras.preprocessing.sequence import pad_sequences
from keras.models import Sequential

import numpy as np
sent_len=8
embedded_docs=pad_sequences(one_hot_rep,padding='pre',maxlen=sent_len)
print(embedded_docs)
# feature representation
dim=10
model=Sequential()
model.add(Embedding(voc_size,dim,input_length=sent_len))
model.compile('adam','mse')
# model.summary()
model.predict(embedded_docs[0])

# embedded_docs[0]
