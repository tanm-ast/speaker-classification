'''
Check the architecture of the model
'''
from uni2ts.model.moirai import MoiraiForecast, MoiraiModule

module = MoiraiModule.from_pretrained("Salesforce/moirai-1.0-R-small")

print("MoiraiModule contents:")
for name, child in module.named_children():
    print(f"  {name}: {type(child).__name__}")