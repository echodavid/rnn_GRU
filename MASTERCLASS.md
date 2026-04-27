# Master Class — Sistemas de Recomendación Secuencial con GRU4Rec

> **Nivel:** Universitario avanzado (6to semestre IA)  
> **Prerequisitos:** Álgebra lineal, cálculo multivariado, Python, nociones de ML  
> **Código de referencia:** Este repositorio — dataset RetailRocket (Kaggle)

---

## Tabla de contenidos

1. [Motivación y contexto](#1-motivación-y-contexto)
2. [Redes Neuronales Recurrentes (RNN Vanilla)](#2-redes-neuronales-recurrentes-rnn-vanilla)
3. [El problema del gradiente que desaparece](#3-el-problema-del-gradiente-que-desaparece)
4. [La celda GRU: compuertas y memoria selectiva](#4-la-celda-gru-compuertas-y-memoria-selectiva)
5. [GRU4Rec: arquitectura completa](#5-gru4rec-arquitectura-completa)
6. [Pipeline de datos: RetailRocket](#6-pipeline-de-datos-retailrocket)
7. [Dataset y DataLoader en PyTorch](#7-dataset-y-dataloader-en-pytorch)
8. [Función de pérdida: Sampled Softmax](#8-función-de-pérdida-sampled-softmax)
9. [Entrenamiento: BPTT y Gradient Clipping](#9-entrenamiento-bptt-y-gradient-clipping)
10. [Métricas de evaluación de ranking](#10-métricas-de-evaluación-de-ranking)
11. [Inferencia y recomendación](#11-inferencia-y-recomendación)
12. [Hiperparámetros y decisiones de diseño](#12-hiperparámetros-y-decisiones-de-diseño)
13. [Ejercicios y preguntas de examen](#13-ejercicios-y-preguntas-de-examen)
14. [Referencias](#14-referencias)

---

## 1. Motivación y contexto

### ¿Por qué recomendación secuencial?

Los sistemas de recomendación tradicionales (filtrado colaborativo, matrix factorization) modelan el **gusto estático** del usuario: asumen que sus preferencias son fijas en el tiempo y que cada interacción es independiente. Esto ignora algo crucial: **el orden importa**.

Cuando un usuario navega en un e-commerce sigue una sesión que tiene estructura temporal:

```
ver zapato rojo → ver zapato azul → ver calcetines → ??? → comprar
```

El modelo debe capturar que el usuario está *en modo zapatos*, no simplemente que "le gustan los zapatos" en general.

### Formulación formal del problema

Dada una sesión de interacciones $S = (i_1, i_2, \ldots, i_T)$ donde cada $i_t \in \mathcal{V}$ (vocabulario de ítems), queremos modelar:

$$P(i_{t+1} = v \mid i_1, i_2, \ldots, i_t) \quad \forall v \in \mathcal{V}$$

Es decir, la distribución de probabilidad del siguiente ítem dado el historial. Esto es exactamente un **modelo de lenguaje sobre ítems** — la misma formulación que un LLM aplica a tokens de texto.

### RetailRocket Dataset

El dataset contiene ~2.7M eventos de comportamiento de ~1.4M usuarios únicos sobre ~235K productos durante 4.5 meses. Cada fila es:

| timestamp | visitorid | event | itemid | transactionid |
|-----------|-----------|-------|--------|---------------|
| ms epoch  | int       | view / addtocart / transaction | int | int/NaN |

Los eventos tienen pesos implícitos de relevancia:

$$w(\text{view}) = 1 \quad w(\text{addtocart}) = 3 \quad w(\text{transaction}) = 5$$

---

## 2. Redes Neuronales Recurrentes (RNN Vanilla)

### La idea central

Una RNN procesa secuencias manteniendo un **estado oculto** $h_t$ que resume todo lo que ha visto hasta el paso $t$. El estado se actualiza recursivamente:

$$h_t = f_\theta(x_t,\ h_{t-1})$$

donde $x_t$ es la entrada en el paso $t$ y $\theta$ son los parámetros aprendibles.

### VanillaRNN — Ecuación completa

$$\boxed{h_t = \tanh\!\bigl(x_t W_x + h_{t-1} W_h + b\bigr)}$$

| Símbolo | Forma | Descripción |
|---------|-------|-------------|
| $x_t$ | $(B, E)$ | Embedding del ítem en el paso $t$ |
| $h_{t-1}$ | $(B, H)$ | Estado oculto anterior |
| $W_x$ | $(E, H)$ | Pesos de entrada |
| $W_h$ | $(H, H)$ | Pesos recurrentes |
| $b$ | $(H,)$ | Sesgo |
| $h_t$ | $(B, H)$ | Nuevo estado oculto |

$B$ = batch size, $E$ = embedding dim, $H$ = hidden size.

### Implementación artesanal (ver [src/models/gru4rec.py](src/models/gru4rec.py))

```python
class VanillaRNNCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.Wx = nn.Linear(input_size,  hidden_size, bias=True)
        self.Wh = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, h):
        # x: (B, E)  h: (B, H)
        return torch.tanh(self.Wx(x) + self.Wh(h))
```

**¿Por qué `tanh`?** Acota la salida en $(-1, 1)$, evitando que el estado oculto explote. Además, su derivada $1 - \tanh^2(z)$ es no nula cerca del origen, lo que permite gradientes útiles.

### El loop temporal explícito

Para una secuencia de longitud $T$:

```python
h = torch.zeros(B, H)
outputs = []
for t in range(T):
    h = cell(x[t], h)   # h: (B, H)
    outputs.append(h)
rnn_out = torch.stack(outputs, dim=1)  # (B, T, H)
```

Este loop es lo que hace `GRU4Rec.encode()`. Es educativamente valioso verlo explícito — en producción se podría usar `nn.GRU` que lo hace en C++ paralelizado.

---

## 3. El problema del gradiente que desaparece

### ¿Qué ocurre durante el backprop?

Para entrenar la RNN con Backpropagation Through Time (BPTT), necesitamos calcular $\frac{\partial \mathcal{L}}{\partial h_0}$. La regla de la cadena produce:

$$\frac{\partial \mathcal{L}}{\partial h_0} = \frac{\partial \mathcal{L}}{\partial h_T} \cdot \prod_{t=1}^{T} \frac{\partial h_t}{\partial h_{t-1}}$$

Cada factor es una matriz Jacobiana:

$$\frac{\partial h_t}{\partial h_{t-1}} = \text{diag}\!\left(1 - h_t^2\right) \cdot W_h^T$$

Si los valores propios de $W_h$ tienen módulo $< 1$, el producto de $T$ matrices converge a **cero exponencialmente** — el gradiente desaparece y las capas tempranas no aprenden.

### Consecuencia práctica

Una RNN Vanilla tiene dificultad para aprender dependencias a más de ~10 pasos. Para secuencias de compras con patrones largos (e.g., "cada mes compra café"), el modelo falla.

### La solución: compuertas aprendibles

La solución no es usar gradientes más grandes ni learning rates mayores — es cambiar la arquitectura. Las **compuertas** permiten que el gradiente fluya directamente por caminos "atajos" sin pasar por multiplicaciones repetidas.

---

## 4. La celda GRU: compuertas y memoria selectiva

La **Gated Recurrent Unit** (Cho et al., 2014) introduce dos compuertas que controlan cuánto del estado pasado olvidar y cuánto de la nueva información incorporar.

### Ecuaciones completas

$$\boxed{z_t = \sigma\!\bigl(x_t W_z + h_{t-1} U_z + b_z\bigr)} \quad \text{(compuerta de actualización)}$$

$$\boxed{r_t = \sigma\!\bigl(x_t W_r + h_{t-1} U_r + b_r\bigr)} \quad \text{(compuerta de reset)}$$

$$\boxed{\tilde{h}_t = \tanh\!\bigl(x_t W_n + (r_t \odot h_{t-1}) U_n + b_n\bigr)} \quad \text{(estado candidato)}$$

$$\boxed{h_t = (1 - z_t) \odot h_{t-1} \;+\; z_t \odot \tilde{h}_t} \quad \text{(estado final)}$$

donde $\sigma$ es la función sigmoide, $\odot$ es el producto elemento a elemento (Hadamard).

### Interpretación intuitiva de cada compuerta

| Compuerta | Valor $\approx 0$ | Valor $\approx 1$ | Intuición |
|-----------|-------------------|-------------------|-----------|
| $z_t$ (actualización) | Conserva $h_{t-1}$ casi intacto | Reemplaza con $\tilde{h}_t$ | "¿Cuánto actualizo mi memoria?" |
| $r_t$ (reset) | Ignora $h_{t-1}$ al calcular candidato | Usa todo $h_{t-1}$ | "¿Cuánto del pasado relevar?" |

**Ejemplo concreto:** Si el usuario lleva 20 páginas viendo electrónica y de repente hace clic en ropa:
- $r_t \approx 0$: el candidato $\tilde{h}_t$ se calcula casi sin mirar el historial de electrónica
- $z_t \approx 0.9$: igual, el modelo decide conservar su memoria de electrónica (puede ser un clic accidental)

### ¿Por qué el gradiente no desaparece?

El camino de gradiente desde $h_t$ hasta $h_{t-1}$ tiene un término aditivo:

$$\frac{\partial h_t}{\partial h_{t-1}} = \text{diag}(1 - z_t) + \ldots$$

El término $\text{diag}(1 - z_t)$ es una identidad parcial — cuando $z_t \approx 0$, el gradiente pasa directamente sin atenuación. Esto es análogo al **ResNet skip connection** pero aprendible.

### Implementación artesanal

```python
class GRUCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        # Compuerta de actualización z
        self.Wz = nn.Linear(input_size,  hidden_size, bias=True)
        self.Uz = nn.Linear(hidden_size, hidden_size, bias=False)
        # Compuerta de reset r
        self.Wr = nn.Linear(input_size,  hidden_size, bias=True)
        self.Ur = nn.Linear(hidden_size, hidden_size, bias=False)
        # Candidato ñ
        self.Wn = nn.Linear(input_size,  hidden_size, bias=True)
        self.Un = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x, h):
        z = torch.sigmoid(self.Wz(x) + self.Uz(h))          # actualización
        r = torch.sigmoid(self.Wr(x) + self.Ur(h))          # reset
        n = torch.tanh(self.Wn(x) + self.Un(r * h))         # candidato
        return (1.0 - z) * h + z * n                        # mezcla
```

**Cuenta de parámetros por celda GRU** con $E = 64, H = 128$:

$$3 \times (E \times H + H \times H + H) = 3 \times (64 \cdot 128 + 128 \cdot 128 + 128) = 3 \times 24\,960 = 74\,880 \text{ params}$$

---

## 5. GRU4Rec: arquitectura completa

### Diagrama de flujo

```
item_seq (B, T)  ← índices enteros, p.ej. [34, 891, 12, ...]
      │
      ▼
 Embedding(n_items → E)          # tabla lookup: cada ítem → vector E-dim
      │
 Dropout(p)
      │
      ▼
 GRUCell_1(E → H)  ─── loop sobre t ───▶  h1_t (B, H)
      │
 Dropout(p)
      │
 GRUCell_2(H → H)  ─── loop sobre t ───▶  h2_t (B, H)
      │
 Dropout(p)
      │
 Projection Linear(H → E)   # si H ≠ E, reduce dimensión
      │
      ▼
  out (B, T, E)               # representación aprendida de cada paso
      │
      ▼
 dot-product con item_emb.weight (n_items, E)
      │
      ▼
  scores (B, T, n_items)      # logit para cada ítem posible
```

### Tied weights (pesos compartidos)

El truco más importante del modelo: **la misma tabla de embeddings** `item_emb` se usa tanto para _codificar_ los ítems de entrada como para _calcular scores_ en la salida:

$$\text{score}(h_t, v) = h_t \cdot e_v^\top$$

donde $e_v$ es la fila $v$ de `item_emb.weight`. Esto:
1. Reduce parámetros a la mitad
2. Fuerza al modelo a aprender un espacio de embeddings coherente
3. El estado oculto $h_t$ "vive" en el mismo espacio que los embeddings de ítems

### Inicialización ortogonal de matrices recurrentes

```python
for cell in self.cells:
    for name, p in cell.named_parameters():
        if p.dim() == 2:
            nn.init.orthogonal_(p)  # matrices recurrentes
        else:
            nn.init.zeros_(p)       # biases
```

Las matrices ortogonales preservan la norma $L_2$ de los vectores. Inicializar $W_h$ así significa que los valores propios tienen módulo exactamente 1 al inicio — el punto de equilibrio entre vanishing y exploding gradients.

### Ejemplo de dimensiones con configuración por defecto

Con `E=64, H=128, num_layers=2, n_items=30000`:

| Componente | Forma | Parámetros |
|-----------|-------|-----------|
| `item_emb` | $(30000, 64)$ | $1\,920\,000$ |
| `GRUCell_1` (capa 1) | $E=64 \to H=128$ | $74\,880$ |
| `GRUCell_2` (capa 2) | $H=128 \to H=128$ | $99\,072$ |
| `proj` (Linear) | $(128, 64)$ | $8\,192$ |
| **Total** | | **~2.1M** |

---

## 6. Pipeline de datos: RetailRocket

### Flujo completo de preprocesamiento

El código en [src/data/loader.py](src/data/loader.py) implementa este pipeline:

#### Paso 1 — Carga (`load_events`)

```python
df = pd.read_csv(path, names=["timestamp","visitorid","event","itemid","transactionid"],
                 dtype={"visitorid": np.int32, "itemid": np.int32})
df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
```

El timestamp original está en milisegundos Unix. `pd.to_datetime(..., unit="ms")` lo convierte a datetime64.

#### Paso 2 — Filtrar ítems raros (`filter_items`)

$$\text{Mantener ítem } v \iff \text{count}(v) \geq \text{min\_item\_freq}$$

Con `min_item_freq=5` se eliminan ítems que aparecen menos de 5 veces. Esto reduce el vocabulario y evita overfitting sobre ítems con poca señal.

#### Paso 3 — Segmentar sesiones (`build_sessions`)

```python
gap = pd.Timedelta(minutes=30)
new_session = ~same_visitor | (time_diff > gap)
df["session_id"] = new_session.cumsum()
```

Definición operacional de sesión: secuencia de eventos de un mismo usuario donde ningún par consecutivo tiene gap > 30 minutos. Es el estándar de la industria (Google Analytics usa este mismo criterio).

#### Paso 4 — Filtrar sesiones cortas

$$\text{Mantener sesión } s \iff |s| \geq \text{min\_session\_length}$$

Con `min_session_length=2` descartamos sesiones de un solo evento (no hay predicción posible con un solo dato).

#### Paso 5 — Codificación a índices contiguos (`encode_items`)

```
itemid real: [461686, 312728, 91890, ...]
item_idx:    [      1,      2,     3, ...]  ← 0 reservado para PAD
```

El índice 0 es el token especial de padding. Los ítems reales empiezan desde 1.

#### Paso 6 — Split temporal (`train_test_split_sessions`)

Las **últimas 20%** sesiones por tiempo van a test. Esto simula el escenario real: el modelo siempre predice el futuro a partir del pasado, nunca al revés (evita data leakage).

**¿Por qué no split aleatorio?** Un split aleatorio mezcla temporalmente train y test — el modelo podría "predecir" el pasado de algo que ya conoce del futuro. En un sistema real, eso nunca ocurriría.

---

## 7. Dataset y DataLoader en PyTorch

### Teacher Forcing

La técnica de entrenamiento estándar para modelos secuenciales: en cada paso $t$, el modelo recibe el ítem **real** $i_t$ como entrada (no su propia predicción anterior):

```
Sesión real:    [A,  B,  C,  D,  E]
Input  (t=0..3): [A,  B,  C,  D]  ← lo que ve el modelo
Target (t=1..4): [B,  C,  D,  E]  ← lo que debe predecir
```

En el código:
```python
def __getitem__(self, idx):
    seq = self.sequences[idx]
    return seq[:-1], seq[1:]   # input, target
```

### Variable-Length Sequences y Padding

Las sesiones tienen longitudes distintas. Para hacer batches necesitamos tensores rectangulares. La solución: **padding** con el índice especial 0.

```python
def pad_collate(batch):
    inputs, targets = zip(*batch)
    lengths = torch.tensor([len(s) for s in inputs])
    inputs_padded  = pad_sequence(inputs,  batch_first=True, padding_value=0)
    targets_padded = pad_sequence(targets, batch_first=True, padding_value=0)
    return inputs_padded, targets_padded, lengths
```

Resultado con `B=3` secuencias de longitudes `[5, 3, 7]`:

```
inputs  = [[a1, a2, a3, a4, a5,  0,  0],
           [b1, b2, b3,  0,  0,  0,  0],
           [c1, c2, c3, c4, c5, c6, c7]]   # shape: (3, 7)
```

### Máscara de padding

Durante entrenamiento y evaluación se genera una máscara booleana para ignorar posiciones padded:

```python
mask = targets != 0        # (B, T) — True donde hay ítem real
hidden_valid = hidden[mask]  # (N, E) — solo posiciones válidas
pos_ids = targets[mask]    # (N,)
```

Esto es crucial: sin la máscara, el modelo intentaría predecir "el próximo ítem después del PAD" — que no tiene sentido.

---

## 8. Función de pérdida: Sampled Softmax

### El problema de escala con Softmax completo

La pérdida ideal sería maximizar $P(i_{t+1} \mid h_t)$ con softmax sobre todos los ítems:

$$\mathcal{L} = -\log P(i^+ \mid h_t) = -\log \frac{\exp(h_t \cdot e_{i^+})}{\sum_{v=1}^{|\mathcal{V}|} \exp(h_t \cdot e_v)}$$

**Problema:** Con $|\mathcal{V}| = 30\,000$ ítems y batch de $N = 5000$ posiciones válidas, el denominador requiere:

$$N \times |\mathcal{V}| \times E = 5000 \times 30000 \times 64 \approx 9.6 \text{ GB de memoria}$$

### Sampled Softmax (solución)

Se samplea un subconjunto $K_\text{neg}$ de negativos aleatoriamente y se calcula el softmax solo sobre $1 + K_\text{neg}$ ítems:

$$\mathcal{L}_\text{sampled} = -\log \frac{\exp(h_t \cdot e_{i^+})}{\exp(h_t \cdot e_{i^+}) + \sum_{j=1}^{K_\text{neg}} \exp(h_t \cdot e_{i^-_j})}$$

Con $K_\text{neg} = 256$, la memoria se reduce a:

$$N \times (1 + K_\text{neg}) \times E = 5000 \times 257 \times 64 \approx 82 \text{ MB}$$

Una reducción de ~120x.

### Implementación en código ([src/training/trainer.py](src/training/trainer.py))

```python
def sampled_softmax_loss(model, hidden_valid, pos_ids, n_neg):
    N = hidden_valid.shape[0]
    n_items = model.item_emb.weight.shape[0]

    # Samplear n_neg negativos uniformemente (con reemplazo — aceptable)
    neg_ids = torch.randint(1, n_items, (N, n_neg), device=hidden_valid.device)

    # Concatenar: positivo en columna 0, negativos en columnas 1..n_neg
    item_ids = torch.cat([pos_ids.unsqueeze(1), neg_ids], dim=1)  # (N, 1+n_neg)

    # Scores via dot-product
    scores = model.score_items(hidden_valid, item_ids)  # (N, 1+n_neg)

    # Cross-entropy: la clase correcta siempre es el índice 0
    labels = torch.zeros(N, dtype=torch.long, device=hidden_valid.device)
    return F.cross_entropy(scores, labels)
```

**¿Por qué es correcto?** El sampled softmax es un estimador sesgado pero consistente de la pérdida real. En la práctica, con $K_\text{neg} = 256$ y vocabularios de miles de ítems, converge a modelos comparables al softmax completo.

### Dot-product como score

```python
def score_items(self, hidden, item_ids):
    item_vecs = self.item_emb(item_ids)    # (N, K, E)
    return torch.einsum("ne,nke->nk", hidden, item_vecs)  # (N, K)
```

`torch.einsum("ne,nke->nk", ...)`: contrae la dimensión `e` (embeddings), produciendo un escalar por par (sample, ítem). Equivalente a:
```python
(hidden.unsqueeze(1) * item_vecs).sum(dim=-1)
```

---

## 9. Entrenamiento: BPTT y Gradient Clipping

### Backpropagation Through Time (BPTT)

Para calcular los gradientes en una RNN, PyTorch despliega el grafo computacional a lo largo del tiempo:

```
x1 → GRU → h1 → GRU → h2 → GRU → h3 → ... → hT → L
              ↑              ↑              ↑
              dL/dh1        dL/dh2        dL/dhT
```

El gradiente fluye hacia atrás a través de **todos** los pasos temporales, multiplicando Jacobianos en cada paso. En la GRU, gracias a las compuertas, estos Jacobianos tienen caminos de bypass que evitan el desvanecimiento.

### Gradient Clipping

Aunque la GRU mitiga el gradiente que desaparece, aún puede **explotar** (valores muy grandes). El clipping normaliza el gradiente si supera una norma máxima:

$$\text{Si } \|\nabla\|_2 > \text{max\_norm}: \quad \nabla \leftarrow \frac{\text{max\_norm}}{\|\nabla\|_2} \cdot \nabla$$

```python
nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

Con `max_norm=1.0`, nunca se aplica un gradiente de norma mayor que 1. Esto estabiliza el entrenamiento sin sesgar la dirección del gradiente.

### Learning Rate Scheduling

```python
self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=3
)
```

Si la métrica de validación (Recall@K) no mejora por 3 épocas, el learning rate se multiplica por 0.5. Esto permite exploración agresiva al inicio y refinamiento fino después.

### Loop de entrenamiento completo

```python
# Para cada batch (inputs, targets, lengths):
hidden = model.encode(inputs)    # (B, T, E)  ← forward pass

mask = targets != 0              # (B, T)     ← ignorar padding
hidden_valid = hidden[mask]      # (N, E)
pos_ids = targets[mask]          # (N,)

loss = sampled_softmax_loss(model, hidden_valid, pos_ids, n_neg)
loss.backward()                  # ← BPTT
nn.utils.clip_grad_norm_(model.parameters(), 1.0)
optimizer.step()
optimizer.zero_grad()
```

---

## 10. Métricas de evaluación de ranking

En sistemas de recomendación, el objetivo no es predecir una clase exacta sino **posicionar bien el ítem relevante** entre todos los candidatos. Se usan métricas de ranking de recuperación de información.

### Recall@K

$$\text{Recall@K} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\!\left[i^+_i \in \text{top-}K(s_i)\right]$$

Fracción de muestras para las que el ítem correcto aparece entre los K más puntuados. Binaria: o está o no está.

```python
_, topk_idx = torch.topk(logits, k, dim=-1)       # (N, K)
hit = (topk_idx == targets.unsqueeze(1)).any(dim=1) # (N,) bool
return hit.float().mean().item()
```

### MRR@K (Mean Reciprocal Rank)

$$\text{MRR@K} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{\text{rank}(i^+_i)}\ \mathbf{1}\!\left[\text{rank}(i^+_i) \leq K\right]$$

Mide la posición del ítem correcto: si está en el puesto 1 contribuye $\frac{1}{1}=1$, en el 2 contribuye $\frac{1}{2}=0.5$, etc. Penaliza más que Recall@K cuando el ítem relevante está al final del top-K.

### NDCG@K (Normalized Discounted Cumulative Gain)

$$\text{DCG@K} = \sum_{k=1}^{K} \frac{\text{rel}_k}{\log_2(k+1)}$$

$$\text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

Con un solo ítem relevante (caso next-item), $\text{IDCG@K} = 1$ (si el ítem estuviera en posición 1) y:

$$\text{NDCG@K} = \frac{1}{\log_2(\text{rank}+1)}\ \mathbf{1}[\text{rank} \leq K]$$

NDCG es más "suave" que MRR: un ítem en posición 2 aporta $\frac{1}{\log_2(3)} \approx 0.63$ en vez de exactamente $0.5$.

```python
positions = torch.arange(2, k+2, dtype=torch.float)
discounts = 1.0 / torch.log2(positions)          # (K,)
dcg = (match * discounts).sum(dim=1)             # (N,)
```

### Comparación de métricas

| Métrica | Sensibilidad a posición | Uso típico |
|---------|------------------------|-----------|
| Recall@K | No (solo si está) | CTR, coverage |
| MRR@K | Sí, abrupta ($1/k$) | Search engines |
| NDCG@K | Sí, suave ($1/\log k$) | Recommendation, IR |

**Valores de referencia (dataset RetailRocket, GRU4Rec):**

| Métrica | Valor típico |
|---------|-------------|
| Recall@10 | ~0.45–0.55 |
| MRR@10 | ~0.20–0.30 |
| NDCG@10 | ~0.25–0.35 |

---

## 11. Inferencia y recomendación

### Score eficiente en evaluación (`score_all_chunked`)

Durante training usamos sampled softmax para ahorrar memoria. Durante evaluación **necesitamos scores reales** contra todos los ítems para calcular el ranking correcto.

El problema: `hidden @ item_emb.weight.T` con $N=10000, |\mathcal{V}|=30000, E=64$ es una matriz de $10000 \times 30000 \times 4$ bytes $\approx 1.2$ GB. Para procesarlo sin saturar la GPU:

```python
@torch.no_grad()
def score_all_chunked(self, hidden, chunk_size=4096):
    emb_w = self.item_emb.weight   # (n_items, E)
    all_scores = torch.empty(hidden.shape[0], self.n_items, ...)
    for start in range(0, self.n_items, chunk_size):
        end = min(start + chunk_size, self.n_items)
        all_scores[:, start:end] = hidden @ emb_w[start:end].T
    return all_scores
```

Con `chunk_size=4096`, cada operación matricial usa máximo $N \times 4096 \times E$ bytes — manejable incluso en CPU.

### Pipeline de predicción en producción

```python
# 1. Cargar el checkpoint (pesos + item mapping)
ckpt = torch.load("checkpoints/best_model.pt", map_location=device)
model.load_state_dict(ckpt["model_state"])

# 2. Convertir IDs reales a índices del vocabulario
seq_idx = [item2idx[i] for i in item_ids if i in item2idx]
item_seq = torch.tensor([seq_idx], dtype=torch.long, device=device)  # (1, T)

# 3. Inferencia
top_indices = model.recommend(item_seq, top_k=10)  # (10,)

# 4. Convertir índices de vuelta a IDs reales
recommended_items = [idx2item[idx.item()] for idx in top_indices]
```

### `model.recommend()` internamente

```python
@torch.no_grad()
def recommend(self, item_seq, top_k=10, chunk_size=4096):
    self.eval()
    hidden  = self.encode(item_seq)               # (1, T, E)
    last_h  = hidden[0, -1, :].unsqueeze(0)       # (1, E) ← solo el último estado
    scores  = self.score_all_chunked(last_h, chunk_size)[0]  # (n_items,)
    scores[0] = float("-inf")                     # excluir PAD idx=0
    _, idx  = torch.topk(scores, k=top_k)
    return idx
```

**Clave conceptual:** Solo se usa `hidden[0, -1, :]` — el estado oculto del **último** paso temporal. Este vector resume toda la sesión del usuario hasta el momento presente.

---

## 12. Hiperparámetros y decisiones de diseño

### Guía de hiperparámetros

| Hiperparámetro | Default | Efecto al aumentar | Cuándo cambiar |
|---|---|---|---|
| `embedding_dim` (E) | 64 | + capacidad, + memoria | Vocabulario muy grande (>100k) |
| `hidden_size` (H) | 128 | + capacidad temporal, + cómputo | Sesiones muy largas, patrones complejos |
| `num_layers` | 2 | + abstracción jerárquica | Raramente >3, riesgo de overfitting |
| `dropout` | 0.2 | + regularización, - capacidad | Si hay overfitting visible |
| `n_neg_samples` | 256 | + precisión del gradiente, + lentitud | Si la loss no converge bien |
| `max_seq_len` | 50 | + contexto, + cómputo cuadrático | Sesiones de compra largas |
| `session_gap_minutes` | 30 | + sesiones fusionadas, + ruido | Depende del dominio |
| `batch_size` | 256 | + estabilidad gradiente, + memoria | Según VRAM disponible |

### ¿Por qué 2 capas GRU?

La primera capa GRU aprende **patrones locales** (ítem A seguido de B), la segunda capa aprende **patrones de orden superior** (patrones de categorías, intenciones de compra). Más de 3 capas raramente ayuda en secuencias de comportamiento (no son tan jerárquicas como el lenguaje).

### Tied Weights vs. Projection Layer separada

Con tied weights: el modelo aprende **un único espacio** donde el estado oculto $h_t$ y los embeddings de ítems coexisten. Un ítem es "relevante" si su vector $e_v$ apunta en la misma dirección que el estado oculto del usuario.

La `proj = Linear(H → E)` existe solo cuando $H \neq E$: proyecta el estado oculto de dimensión $H$ al espacio compartido de dimensión $E$ donde viven los embeddings.

---

## 13. Ejercicios y preguntas de examen

### Nivel 1 — Comprensión conceptual

**E1.** Sin ver el código, escribe las 4 ecuaciones de la celda GRU indicando qué función de activación usa cada una y por qué.

**E2.** Explica por qué el índice 0 está reservado para PAD y no se usa como ítem real. ¿Qué pasaría si lo usaras como ítem real?

**E3.** Compara Recall@10 con NDCG@10. ¿En qué escenario NDCG@10 > Recall@10 es imposible? ¿Y NDCG@10 < Recall@10?

**E4.** La función `score_all_chunked` usa `@torch.no_grad()`. ¿Por qué no se usa durante el entrenamiento? ¿Qué pasaría si sí se usara?

### Nivel 2 — Análisis del código

**E5.** En `pad_collate`, las secuencias se ordenan implícitamente de mayor a menor longitud. ¿Por qué sería necesario esto en una implementación con `nn.GRU` + `pack_padded_sequence`? ¿Es necesario en nuestra implementación artesanal?

**E6.** En `sampled_softmax_loss`, los negativos se samplea con `torch.randint`. ¿Podría ocurrir que un negativo sea igual al positivo? ¿Qué efecto tendría en el entrenamiento? ¿Cómo lo corregirías?

**E7.** El trainer usa `ReduceLROnPlateau` sobre `Recall@K`. ¿Por qué sobre Recall@K y no sobre la pérdida de validación?

**E8.** En `GRU4Rec._init_weights`, se usa `orthogonal_` para matrices 2D y `zeros_` para biases. ¿Por qué inicializar los biases a cero? Investiga qué pasaría con biases negativos en la compuerta $z$ (forget gate).

### Nivel 3 — Implementación

**E9.** Implementa una `LSTMCell` desde cero con las 4 ecuaciones de LSTM (input gate, forget gate, output gate, cell state). Úsala en lugar de `GRUCell` pasando `rnn_type="lstm"` en la config.

**E10.** Modifica `GRU4Rec.encode()` para que soporte bidireccionalidad (procesar la secuencia también de derecha a izquierda y concatenar los estados). ¿Qué dimensiones cambian?

**E11.** Implementa `BPR_loss` (Bayesian Personalized Ranking) como alternativa a sampled softmax:
$$\mathcal{L}_\text{BPR} = -\frac{1}{N} \sum_{i=1}^{N} \log \sigma\!\bigl(\text{score}(h_i, i^+) - \text{score}(h_i, i^-)\bigr)$$
¿En qué casos preferirías BPR sobre sampled softmax?

**E12.** El split temporal actual toma las últimas $p\%$ sesiones globalmente. Propone e implementa un split por usuario: para cada usuario, el 80% de sus sesiones más antiguas van a train y el 20% más recientes a test.

### Nivel 4 — Investigación

**E13.** GRU4Rec original (Hidasi et al., 2015) usa **session-based recommendations** sin identidad de usuario explícita — cada sesión es anónima. ¿Qué ventajas y desventajas tiene esto en comparación con sistemas que sí almacenan el historial de usuario a largo plazo?

**E14.** Propone una modificación de la arquitectura para incorporar features de los ítems (precio, categoría, marca) además del item ID. ¿Cómo cambiaría el embedding de entrada?

**E15.** El dataset tiene 3 tipos de evento (view, addtocart, transaction) con pesos distintos. Actualmente solo se usan los `view`. Diseña un mecanismo de atención o ponderación para que el modelo distinga entre estos tipos de interacción.

---

## 14. Referencias

### Papers fundamentales

1. **Cho, K. et al. (2014)**. *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation*. EMNLP 2014. — Propone la arquitectura GRU original.

2. **Hidasi, B. et al. (2016)**. *Session-based Recommendations with Recurrent Neural Networks*. ICLR 2016. — GRU4Rec original aplicado a recomendación.

3. **Hochreiter, S. & Schmidhuber, J. (1997)**. *Long Short-Term Memory*. Neural Computation. — La LSTM previa a la GRU.

4. **Jean, S. et al. (2015)**. *On Using Very Large Target Vocabulary for Neural Machine Translation*. ACL 2015. — Fundamenta el sampled softmax.

5. **Rendle, S. et al. (2009)**. *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI 2009. — Alternativa de pérdida para recomendación.

### Recursos adicionales

- **RetailRocket Dataset:** https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset
- **The Annotated Transformer** (Harvard NLP): para comparar con arquitecturas de atención
- **cs231n Lecture 10** (Stanford): RNNs, LSTMs, Language Models — la mejor introducción visual
- **d2l.ai Capítulo 9**: Recurrent Neural Networks — con código interactivo

### Arquitecturas modernas que suceden a GRU4Rec

| Modelo | Año | Novedad principal |
|--------|-----|------------------|
| SASRec | 2018 | Self-attention sobre secuencia (Transformer) |
| BERT4Rec | 2019 | Masked item prediction (bidireccional) |
| S3-Rec | 2020 | Pre-training con múltiples objetivos auxiliares |
| LLM4Rec | 2023 | Recomendación con Large Language Models |

GRU4Rec sigue siendo competitivo en datasets pequeños y baja latencia de inferencia. Para datasets grandes y alta calidad, SASRec/BERT4Rec son preferibles.

---

## Apéndice A — Cheatsheet de dimensiones

```
B  = batch size          (e.g. 256)
T  = longitud secuencia  (máx, tras padding)
E  = embedding dim       (e.g. 64)
H  = hidden size         (e.g. 128)
V  = vocabulario ítems   (e.g. 30 000)
N  = posiciones válidas  (no-PAD en el batch) = B*T - n_padding
K  = negativos sampled   (e.g. 256)

item_emb.weight          (V, E)
encode(item_seq)  output (B, T, E)
score_items(h, ids)      (N, 1+K)
score_all_chunked(h)     (N, V)
```

## Apéndice B — Comandos útiles del proyecto

```bash
# Instalar dependencias
pip install -r requirements.txt

# Entrenar con configuración por defecto
python train.py

# Entrenar con hiperparámetros personalizados
python train.py --epochs 30 --hidden_size 256 --n_neg 512

# Evaluar checkpoint guardado
python evaluate.py

# Predecir para una sesión de usuario
python predict.py --items 461686 312728 91890 --top_k 10

# Script de entrenamiento con activación del entorno
bash run.sh
```

## Apéndice C — Checklist de debugging

Cuando el modelo no converge o da resultados malos:

- [ ] **Loss no baja:** Verifica que el padding se está enmascarando. Sin máscara, ~90% de las muestras son ruido.
- [ ] **Loss explota:** Gradient clipping está activo? max_norm demasiado alto?
- [ ] **Recall@K ≈ 0:** ¿El vocabulario de test incluye ítems no vistos en train? Verifica el item mapping.
- [ ] **Lentísimo:** ¿Estás usando CPU con `chunk_size` pequeño? Aumenta a 4096 o usa GPU.
- [ ] **OOM en GPU:** Reduce `batch_size` o `n_neg_samples`. Con n_neg=64 aún converge bien.
- [ ] **Overfitting (train » valid):** Aumenta `dropout` (0.3-0.5) o `weight_decay`.
- [ ] **Underfitting (ambas pérdidas altas):** Aumenta `hidden_size` o `num_layers`.
