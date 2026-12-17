#pragma once

#include "ClothingSimulationFactory.h"
#include "NeDOClothingSimulationFactory.generated.h"

/** Creates NeDO simulations for the clothing assets that carry an enabled UNeDOClothConfig. */
UCLASS(MinimalAPI)
class UNeDOClothingSimulationFactory final : public UClothingSimulationFactory
{
	GENERATED_BODY()

public:
	virtual IClothingSimulationInterface* CreateSimulation() const override;
	virtual void DestroySimulation(IClothingSimulationInterface* InSimulation) const override;
	virtual bool SupportsAsset(const UClothingAssetBase* InAsset) const override;
	virtual bool SupportsRuntimeInteraction() const override { return false; }
	virtual UClothingSimulationInteractor* CreateInteractor() override { return nullptr; }
	virtual TArrayView<const TSubclassOf<UClothConfigBase>> GetClothConfigClasses() const override;
	virtual const UEnum* GetWeightMapTargetEnum() const override;
};
