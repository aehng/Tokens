from zip2zip import Zip2ZipTokenizer

tok = Zip2ZipTokenizer.from_pretrained('epfl-dlab/zip2zip-Phi-3.5-mini-instruct-v0.1')
gen_ids = [13, 4290, 29901, 15038, 353, 518, 29896, 29892, 29871, 29906, 32281]

print("Testing gen_ids alone:")
try:
    res = tok.decode(gen_ids)
    print("Success:", res)
except Exception as e:
    print("Caught expected exception:", type(e), e)
