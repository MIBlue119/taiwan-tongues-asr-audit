"""Small independent map-input probe only."""
import datasets,sys
print(sys.executable,datasets.__version__)
def sample(b):
    print(type(b).__name__,b.get('lang'),isinstance(b,dict),b.get('lang') if isinstance(b,dict) else None)
    return {'seen':True}
datasets.Dataset.from_dict(dict(lang=['zh','en'])).map(sample)
