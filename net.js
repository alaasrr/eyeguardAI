// Tiny runtime: runs the exported Keras MobileNetV2 graph with TensorFlow.js ops.
(function (root) {
  function loadNet(tf, graph, buffer) {
    const f = new Float32Array(buffer);
    const W = r => tf.tensor(f.subarray(r.o, r.o + r.s.reduce((a, b) => a * b, 1)), r.s);
    const ops = graph.ops.map(o => {
      const p = Object.assign({}, o);
      if (o.k) p.K = W(o.k);
      if (o.b) p.B = W(o.b);
      if (o.scale) { p.S = W(o.scale); p.H = W(o.shift); }
      return p;
    });
    return { ops, out: graph.out, DK: W(graph.dense.k), DB: W(graph.dense.b) };
  }
  function runNet(tf, net, x) {
    return tf.tidy(() => {
      const T = {};
      for (const o of net.ops) {
        const a = o.in.map(n => T[n]);
        let y;
        switch (o.t) {
          case 'InputLayer': y = x; break;
          case 'Conv2D': y = tf.conv2d(a[0], o.K, o.stride, o.pad); if (o.B) y = y.add(o.B); break;
          case 'DepthwiseConv2D': y = tf.depthwiseConv2d(a[0], o.K, o.stride, o.pad); if (o.B) y = y.add(o.B); break;
          case 'BatchNormalization': y = a[0].mul(o.S).add(o.H); break;
          case 'ReLU': y = o.max != null ? tf.clipByValue(a[0], 0, o.max) : tf.relu(a[0]); break;
          case 'ZeroPadding2D': y = tf.pad(a[0], [[0, 0], o.p[0], o.p[1], [0, 0]]); break;
          case 'Add': y = tf.add(a[0], a[1]); break;
          case 'GlobalAveragePooling2D': y = tf.mean(a[0], [1, 2]); break;
          default: throw new Error('op ' + o.t);
        }
        T[o.n] = y;
      }
      return tf.matMul(T[net.out], net.DK).add(net.DB);
    });
  }
  root.EyeNet = { loadNet, runNet };
  if (typeof module !== 'undefined') module.exports = root.EyeNet;
})(typeof window !== 'undefined' ? window : globalThis);
