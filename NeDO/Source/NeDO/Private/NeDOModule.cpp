#include "ClothingSimulationFactory.h"
#include "Features/IModularFeatures.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "NeDOClothingSimulationFactory.h"
#include "NeDOSolver.h"
#include "ShaderCore.h"

class FNeDOModule final : public IModuleInterface, public IClothingSimulationFactoryClassProvider
{
public:
	virtual void StartupModule() override
	{
		AddShaderSourceDirectoryMapping(TEXT("/Plugin/NeDO"), FPaths::Combine(IPluginManager::Get().FindPlugin(TEXT("NeDO"))->GetBaseDir(), TEXT("Shaders")));
		FNeDOSolver::Startup();

		// Every cloth asset is offered to the providers in turn, and Chaos takes any. NeDO goes first and only takes
		// the assets set up for it; whatever it declines still falls to Chaos.
		IModularFeatures& Features = IModularFeatures::Get();
		Features.LockModularFeatureList();
		const TArray<IClothingSimulationFactoryClassProvider*> Others = Features.GetModularFeatureImplementations<IClothingSimulationFactoryClassProvider>(FeatureName);
		Features.UnlockModularFeatureList();
		for (IClothingSimulationFactoryClassProvider* Other : Others) Features.UnregisterModularFeature(FeatureName, Other);
		Features.RegisterModularFeature(FeatureName, this);
		for (IClothingSimulationFactoryClassProvider* Other : Others) Features.RegisterModularFeature(FeatureName, Other);
	}

	virtual void ShutdownModule() override
	{
		IModularFeatures::Get().UnregisterModularFeature(FeatureName, this);
		FNeDOSolver::Shutdown();
	}

	virtual TSubclassOf<UClothingSimulationFactory> GetClothingSimulationFactoryClass() const override
	{
		return UNeDOClothingSimulationFactory::StaticClass();
	}
};

IMPLEMENT_MODULE(FNeDOModule, NeDO)
