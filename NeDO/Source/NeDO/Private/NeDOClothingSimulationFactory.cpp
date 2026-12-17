#include "NeDOClothingSimulationFactory.h"

#include "ClothingAsset.h"
#include "HAL/IConsoleManager.h"
#include "Misc/App.h"
#include "NeDOClothConfig.h"
#include "NeDOSimulation.h"
#include "PointWeightMap.h"
#include "RHI.h"

namespace
{
TAutoConsoleVariable<int32> CVarEnable(TEXT("nedo.Enable"), 1,
	TEXT("NeDO: 1 solves the cloth set up for it with NeDO, 0 leaves all cloth to Chaos. Takes effect as cloth is (re)created."));
}

IClothingSimulationInterface* UNeDOClothingSimulationFactory::CreateSimulation() const
{
	return new FNeDOSimulation();
}

void UNeDOClothingSimulationFactory::DestroySimulation(IClothingSimulationInterface* InSimulation) const
{
	delete static_cast<FNeDOSimulation*>(InSimulation);
}

bool UNeDOClothingSimulationFactory::SupportsAsset(const UClothingAssetBase* InAsset) const
{
	const UClothingAssetCommon* const Asset = Cast<UClothingAssetCommon>(InAsset);
	const UNeDOClothConfig* const Config = Asset ? Asset->GetClothConfig<UNeDOClothConfig>() : nullptr;
	// NeDO needs the GPU; a server without one, or an old one, leaves the cloth to Chaos.
	return Config && Config->bEnabled && CVarEnable.GetValueOnAnyThread() != 0 && FApp::CanEverRender()
		&& GMaxRHIFeatureLevel >= ERHIFeatureLevel::SM5 && !Asset->LodData.IsEmpty();
}

TArrayView<const TSubclassOf<UClothConfigBase>> UNeDOClothingSimulationFactory::GetClothConfigClasses() const
{
	static const TSubclassOf<UClothConfigBase> Classes[] = { UNeDOClothConfig::StaticClass() };
	return Classes;
}

const UEnum* UNeDOClothingSimulationFactory::GetWeightMapTargetEnum() const
{
	return StaticEnum<EWeightMapTargetCommon>();
}
