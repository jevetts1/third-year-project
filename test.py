import os, multiprocessing as mp

def f():
    print(os.environ.get("HSA_OVERRIDE_GFX_VERSION"))

if __name__ == "__main__":
    mp.set_start_method("spawn")
    f()
    p = mp.Process(target=f)
    p.start()
    p.join()