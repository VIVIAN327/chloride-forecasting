from spec5 import *
import numpy as np
import benchmark
from benchmark import arch
from window_data import build

class WindowJob(benchmark.Job):
    def cnn(self):
        import tensorflow as tf
        tf.config.set_visible_devices([],"GPU")
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.threading.set_intra_op_parallelism_threads(2)
        d = self.d
        model = arch.cnn(self.root, len(d.columns), seed=self.seed, equal_loss=self.plan["equal_loss"])
        self.metadata["parameters"] = model.count_params()
        path = self.checkpoint/"cnn.weights.h5"
        sequence = build(d,self.plan["width"])
        def inputs(s):
            return dict(sequence=sequence[s-48],last_scaled=d.cnn[s-1,self.j,None],
                        future_weather=np.zeros((len(s),12,24),dtype=np.float32))
        def predict():
            st = self.s[self.part]
            pred = []
            for begin in range(0,len(st),256):
                b = inputs(st[begin:begin+256])
                delta = infer(b)
                pred.append(d.transforms.decode(delta.numpy(), self.j, last_scaled=b["last_scaled"]))
            return np.concatenate(pred)
        @tf.function(reduce_retracing=True)
        def infer(x):
            return model(x,training=False)
        if self.train:
            y = self.actual(self.s["train"])
            z = np.log1p(y) if d.transforms.logged[self.j] else y
            z = z*d.transforms.scale[self.j]+d.transforms.offset[self.j]
            labels = (z-d.cnn[self.s["train"]-1,self.j,None]).astype("float32")
            best, bad, lr_bad = np.inf,0,0
            @tf.function(reduce_retracing=True)
            def train_batch(x,y):
                with tf.GradientTape() as tape:
                    pred = model(x,training=True)
                    loss = model.compiled_loss(y,pred,regularization_losses=model.losses)
                g = tape.gradient(loss, model.trainable_variables)
                model.optimizer.apply_gradients(zip(g,model.trainable_variables))
                return loss
            # Fixed batch order from the old callback, with no second sequence shuffle.
            for epoch in range(self.epochs):
                order = self.order(len(labels),epoch)
                running = 0.
                for begin in range(0,len(order),128):
                    ids=order[begin:begin+128]
                    loss = train_batch(inputs(self.s["train"][ids]),labels[ids])
                    running += float(loss)*len(ids)
                score = float(np.abs(predict()-self.act).mean())
                if not np.isfinite(running+score):
                    raise ValueError("Non-finite CNN result")
                if score < best-1e-6:
                    best, bad, lr_bad = score, 0, 0
                    self.metadata["selected_epoch"] = epoch+1
                    model.save_weights(str(path))
                else:
                    bad += 1
                    lr_bad += 1
                if lr_bad>=3:
                    model.optimizer.learning_rate.assign(max(
                        float(model.optimizer.learning_rate)*.5,1e-6))
                    lr_bad=0
                self.track(epoch=epoch+1, train_loss=running/len(order), validation_mae=score, best=best)
                if bad>=8:
                    break
        model.load_weights(str(path))
        return predict()


if __name__=="__main__":
    r,st,phase=Path(sys.argv[1]),sys.argv[2],sys.argv[3]
    p=verify_plan(r)
    assert st in A and phase in ('fit','test')
    assert not b.rc(r,phase,M,st).exists()
    if phase=='test':
        assert b.rd(r/'checkpoints_locked.json')['plan_hash']==b.sha(r/'plan.json')
    j=WindowJob(str(r),M,st,phase)
    j.metadata['width']=p['width']
    j.run()
