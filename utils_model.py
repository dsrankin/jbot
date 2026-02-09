from imports import *

class AddClsToken(Layer):
    # add [CLS] token: (batch, n_tokens, d_model) -> (batch, n_tokens+1, d_model)
    def __init__(self, d_model, learnable=True, **kw):
        super().__init__(**kw)
        self.d_model = d_model
        self.learnable = learnable

    def build(self, input_shape):
        if self.learnable:
            self.cls = self.add_weight(
                name="cls_token",
                shape=(1, 1, self.d_model),
                initializer="zeros",
                trainable=True,
            )
        super().build(input_shape)

    def call(self, x):
        if self.learnable:
            cls_token = tf.tile(self.cls, [tf.shape(x)[0], 1, 1])
        else:
            cls_token = tf.zeros((tf.shape(x)[0], 1, self.d_model), dtype=x.dtype)
        return tf.concat([cls_token, x], axis=1)

def eta_phi_pt_to_4vec(x):
    eta = x[..., 0]
    phi = x[..., 1]
    pt = x[..., 2]
    valid = x[..., 3] > 0.5

    px = pt * tf.cos(phi)
    py = pt * tf.sin(phi)
    pz = pt * tf.sinh(eta)
    energy = pt * tf.cosh(eta)

    vec = tf.stack([energy, px, py, pz], axis=-1)
    vec = tf.where(valid[..., None], vec, tf.zeros_like(vec))
    return vec

def minkowski_dot(v, w):
    t_v = v[..., 0]
    t_w = w[..., 0]
    x_v = v[..., 1:]
    x_w = w[..., 1:]
    t_dot = t_v * t_w
    x_dot = tf.reduce_sum(x_v * x_w, axis=-1)
    return t_dot - x_dot

def minkowski_norm(v):
    return minkowski_dot(v, v)

class LorentzTokenEmbedding(Layer):
    def __init__(self, d_model, **kwargs):
        super().__init__(**kwargs)
        if d_model % 4 != 0:
            raise ValueError("d_model must be divisible by 4 for Lorentz channels.")
        self.d_model = d_model
        self.units = d_model
        self.channels = d_model // 4
        self.scale = Dense(self.channels, activation="gelu")

    def call(self, x):
        vec = eta_phi_pt_to_4vec(x)
        norm = minkowski_norm(vec)[..., None]
        scales = self.scale(norm)
        vec = vec[:, :, None, :] * scales[..., None]
        return tf.reshape(vec, (tf.shape(x)[0], tf.shape(x)[1], self.d_model))

class LorentzEquivariantAttention(Layer):
    def __init__(self, n_heads, channels, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        if channels % n_heads != 0:
            raise ValueError("channels must be divisible by n_heads.")
        self.n_heads = n_heads
        self.channels = channels
        self.dropout = Dropout(dropout)

    def call(self, vec):
        # vec: (B,N,C,4)
        b = tf.shape(vec)[0]
        n = tf.shape(vec)[1]
        c_head = self.channels // self.n_heads
        v = tf.reshape(vec, (b, n, self.n_heads, c_head, 4))
        v = tf.transpose(v, (0, 2, 1, 3, 4))  # (B,H,N,C_h,4)

        t_v = v[..., 0]
        x_v = v[..., 1:]
        t_dot = tf.einsum("bhnc,bhmc->bhnm", t_v, t_v)
        x_dot = tf.einsum("bhnck,bhmck->bhnm", x_v, x_v)
        logits = (t_dot - x_dot) / tf.sqrt(tf.cast(c_head, vec.dtype))
        attn = tf.nn.softmax(logits, axis=-1)
        attn = self.dropout(attn)

        out = tf.einsum("bhnm,bhmcd->bhncd", attn, v)
        out = tf.transpose(out, (0, 2, 1, 3, 4))
        out = tf.reshape(out, (b, n, self.channels, 4))
        return out

class LorentzEquivariantFFN(Layer):
    def __init__(self, channels, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.scale = Dense(channels, activation="gelu")
        self.proj = Dense(channels)
        self.dropout = Dropout(dropout)

    def call(self, vec):
        norm = minkowski_norm(vec)
        scale = self.proj(self.scale(norm))
        scale = self.dropout(scale)
        return vec + scale[..., None] * vec

class LorentzEquivariantTransformerBlock(Layer):
    def __init__(self, d_model, n_heads, **kwargs):
        super().__init__(**kwargs)
        if d_model % 4 != 0:
            raise ValueError("d_model must be divisible by 4 for Lorentz channels.")
        self.channels = d_model // 4
        self.attn = LorentzEquivariantAttention(n_heads, self.channels)
        self.drop = Dropout(0.2)
        self.ffn = LorentzEquivariantFFN(self.channels)

    def call(self, x):
        b = tf.shape(x)[0]
        n = tf.shape(x)[1]
        vec = tf.reshape(x, (b, n, self.channels, 4))
        vec = vec + self.drop(self.attn(vec))
        vec = self.ffn(vec)
        return tf.reshape(vec, (b, n, self.channels * 4))

class TransformerBlock(Layer):
    def __init__(self, d_model, n_heads, **kwargs):
        super().__init__(**kwargs)
        self.mha = MultiHeadAttention(n_heads, d_model // n_heads)
        self.ln1 = LayerNormalization(epsilon=1e-6)
        self.ln2 = LayerNormalization(epsilon=1e-6)
        self.ffn = tf.keras.Sequential([Dense(d_model * 4, activation="gelu"), Dense(d_model)])
        self.drop1 = Dropout(0.2)
        self.drop2 = Dropout(0.2)

    def call(self, x):
        attn_out = self.mha(x, x)
        attn_out = self.ln1(x + self.drop1(attn_out))
        ffn_out = self.ffn(attn_out)
        ffn_out = self.ln2(attn_out + self.drop2(ffn_out))
        return ffn_out

def build_backbone(d_model, n_heads, n_layers, use_lorentz=False, name="backbone"):
    x_in = keras.Input((30, 4), name='particles_in') 
    if use_lorentz:
        x = LorentzTokenEmbedding(d_model, name="token_embedding")(x_in)
        x = AddClsToken(d_model, learnable=False, name="prepend_cls")(x)
    else:
        x = Dense(d_model, name="token_embedding")(x_in)
        x = AddClsToken(d_model, learnable=True, name="prepend_cls")(x)
    for i in range(n_layers):
        if use_lorentz:
            x = LorentzEquivariantTransformerBlock(d_model, n_heads, name=f"block_{i}")(x)
        else:
            x = TransformerBlock(d_model, n_heads, name=f"block_{i}")(x)

    cls_out = x[:, 0]
    particle_out = x[:, 1:]
    model = keras.Model(x_in, [cls_out, particle_out], name=name)
    model.use_lorentz = use_lorentz
    return model

def build_proj_head(d_in, d_proj, name):
    head = keras.Sequential([
        Dense(d_proj*8, activation='gelu'),
        Dense(d_proj),
        Lambda(lambda t: tf.math.l2_normalize(t, -1))
    ], name=name)
    head.build((None, None, d_in))
    return head

class MaskTokens(keras.layers.Layer):
    def __init__(self, d_model, init_std=0.02, use_lorentz=False, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.init_std = init_std
        self.use_lorentz = use_lorentz

    def build(self, input_shape):
        if not self.use_lorentz:
            self.mask_token = self.add_weight(
                name="mask_token",
                shape=(self.d_model,),
                initializer=keras.initializers.RandomNormal(stddev=self.init_std),
                trainable=True,
            )
        super().build(input_shape)

    def call(self, embeddings, mask_bool):
        float_mask = tf.cast(mask_bool, embeddings.dtype)[..., None]
        if self.use_lorentz:
            return embeddings * (1.0 - float_mask)
        return embeddings * (1.0 - float_mask) + self.mask_token[None, None, :] * float_mask

def build_mlp(dim_in, n_classes, name="mlp"):
    x_in = Input(shape=(dim_in,))
    x = Dense(dim_in*2, activation='gelu')(x_in)
    x = Dropout(0.2)(x)
    x = Dense(dim_in*1, activation='gelu')(x)
    x = Dropout(0.2)(x)
    x = Dense(n_classes, activation='softmax')(x)
    return tf.keras.models.Model(x_in, x, name=name)

def load_finetune(backbone_file, mlp_file, d_model, n_heads, n_layers, n_classes, use_lorentz=False):
    backbone = build_backbone(d_model, n_heads, n_layers, use_lorentz=use_lorentz, name="backbone")
    backbone.load_weights(f"models/{backbone_file}.weights.h5")
    mlp = build_mlp(d_model, n_classes=n_classes, name="mlp")
    mlp.load_weights(f"models/{mlp_file}.weights.h5")
    x_in = tf.keras.Input((30,4))
    cls, _ = backbone(x_in)
    x_out = mlp(cls)
    model = tf.keras.models.Model(x_in, x_out, name="model")
    return backbone, mlp, model
