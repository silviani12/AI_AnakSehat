import json, pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from typing import Dict

class NeuralDecisionTree(layers.Layer):
    def __init__(self, depth, num_classes, regularization=0.01, **kwargs):
        super().__init__(**kwargs)
        self.depth=depth; self.num_classes=num_classes
        self.num_leaves=2**depth; self.regularization=regularization
    def build(self, input_shape):
        d = input_shape[-1]
        self.pi = self.add_weight('pi', shape=(d, self.num_leaves),
            initializer='glorot_uniform',
            regularizer=keras.regularizers.l2(self.regularization), trainable=True)
        self.leaf_classes = self.add_weight('leaf_classes',
            shape=(self.num_leaves, self.num_classes),
            initializer='glorot_uniform', trainable=True)
        self.built = True
    def call(self, inputs, **kwargs):
        mu = tf.sigmoid(tf.matmul(inputs, self.pi))
        mu = tf.expand_dims(mu, -1)
        mu = tf.concat([mu, 1.0-mu], -1)
        lp = tf.reduce_prod(tf.reshape(mu, [tf.shape(inputs)[0], self.num_leaves*2]),
            axis=-1, keepdims=True)
        lp = tf.reshape(lp, [tf.shape(inputs)[0], self.num_leaves])
        return tf.matmul(lp, tf.nn.softmax(self.leaf_classes, axis=-1))
    def get_config(self):
        c=super().get_config(); c.update({'depth':self.depth,
            'num_classes':self.num_classes,'regularization':self.regularization}); return c
    @classmethod
    def from_config(cls, config): return cls(**config)

class NeuralDecisionForest(layers.Layer):
    def __init__(self, num_trees, depth, num_classes, regularization=0.01, **kwargs):
        super().__init__(**kwargs)
        self.num_trees=num_trees; self.depth=depth
        self.num_classes=num_classes; self.regularization=regularization
        self.trees=[NeuralDecisionTree(depth=depth, num_classes=num_classes,
            regularization=regularization, name=f"tree_{i}") for i in range(num_trees)]
    def call(self, inputs, **kwargs):
        return tf.reduce_mean(tf.stack([t(inputs) for t in self.trees], axis=0), axis=0)
    def get_config(self):
        c=super().get_config(); c.update({'num_trees':self.num_trees,'depth':self.depth,
            'num_classes':self.num_classes,'regularization':self.regularization}); return c
    @classmethod
    def from_config(cls, config): return cls(**config)

app = FastAPI(title="AnakSehat AI", description="Prediksi stunting balita", version="3.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"])

with open("exported_model/model_metadata.json") as f: metadata = json.load(f)
with open("exported_model/scaler.pkl", "rb") as f:    scaler   = pickle.load(f)
STUNTING_CLASSES = metadata["output_cls_classes"]

model = keras.models.load_model("exported_model/anaksehat_model.keras",
    custom_objects={"NeuralDecisionTree": NeuralDecisionTree,
                    "NeuralDecisionForest": NeuralDecisionForest})
print(f"Model loaded: {metadata['model_name']} v{metadata['version']}")

class BalitaInput(BaseModel):
    umur_bulan    : float = Field(..., ge=0,  le=59)
    tinggi_cm     : float = Field(..., ge=30, le=130)
    berat_kg      : float = Field(..., ge=1,  le=30)
    jenis_kelamin : str   = Field(...)
    wasting_enc   : int   = Field(..., ge=0,  le=3)
    @field_validator("jenis_kelamin")
    @classmethod
    def validate_jk(cls, v):
        if v not in ["Laki-laki","Perempuan"]: raise ValueError("Harus Laki-laki atau Perempuan")
        return v

class PrediksiOutput(BaseModel):
    stunting_class: str; probabilities: Dict[str,float]; confidence: float

@app.get("/")
def health_check():
    return {"status":"ok","model":metadata["model_name"],
            "version":metadata["version"],"accuracy":f"{metadata['eval_test']['accuracy_pct']}%"}

@app.post("/predict", response_model=PrediksiOutput)
def predict(data: BalitaInput):
    try:
        jk = 1 if data.jenis_kelamin=="Laki-laki" else 0
        X  = np.array([[data.umur_bulan,data.tinggi_cm,data.berat_kg,
                         jk,data.wasting_enc]], dtype=np.float32)
        raw  = model.predict(scaler.transform(X), verbose=0)
        p    = raw[0]; cls = int(np.argmax(p))
        return PrediksiOutput(stunting_class=STUNTING_CLASSES[cls],
            probabilities={c:round(float(v),4) for c,v in zip(STUNTING_CLASSES,p)},
            confidence=round(float(p[cls])*100,2))
    except Exception as e: raise HTTPException(status_code=500, detail=str(e))
