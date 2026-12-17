#include "ClothingSimulationFactory.h"
#include "Features/IModularFeatures.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/CoreDelegates.h"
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
		// the assets set up for it; whatever it declines still falls to Chaos. Modules loaded later may register after
		// it, so the order is checked again once the engine is up.
		IModularFeatures::Get().RegisterModularFeature(FeatureName, this);
		GoFirst();
		PostEngineInit = FCoreDelegates::OnPostEngineInit.AddRaw(this, &FNeDOModule::GoFirst);
	}

	/** Puts NeDO at the head of the list the engine asks for each clothing asset. */
	void GoFirst()
	{
		IModularFeatures& Features = IModularFeatures::Get();
		auto List = [&]
		{
			Features.LockModularFeatureList();
			TArray<IClothingSimulationFactoryClassProvider*> All = Features.GetModularFeatureImplementations<IClothingSimulationFactoryClassProvider>(FeatureName);
			Features.UnlockModularFeatureList();
			return All;
		};
		TArray<IClothingSimulationFactoryClassProvider*> Others = List();
		if (!Others.IsEmpty() && Others[0] == this) return;
		Others.Remove(this);
		// The list's order follows registration, one way or the other: try NeDO first, then last.
		for (IClothingSimulationFactoryClassProvider* Other : Others) Features.UnregisterModularFeature(FeatureName, Other);
		Features.UnregisterModularFeature(FeatureName, this);
		Features.RegisterModularFeature(FeatureName, this);
		for (IClothingSimulationFactoryClassProvider* Other : Others) Features.RegisterModularFeature(FeatureName, Other);
		if (List()[0] != this)
		{
			for (IClothingSimulationFactoryClassProvider* Other : Others) Features.UnregisterModularFeature(FeatureName, Other);
			Features.UnregisterModularFeature(FeatureName, this);
			for (IClothingSimulationFactoryClassProvider* Other : Others) Features.RegisterModularFeature(FeatureName, Other);
			Features.RegisterModularFeature(FeatureName, this);
		}
		UE_LOG(LogTemp, Log, TEXT("NeDO: asked first for cloth among %d clothing solvers: %s"), Others.Num() + 1, List()[0] == this ? TEXT("yes") : TEXT("no"));
	}

	virtual void ShutdownModule() override
	{
		FCoreDelegates::OnPostEngineInit.Remove(PostEngineInit);
		IModularFeatures::Get().UnregisterModularFeature(FeatureName, this);
		FNeDOSolver::Shutdown();
	}

	FDelegateHandle PostEngineInit;

	virtual TSubclassOf<UClothingSimulationFactory> GetClothingSimulationFactoryClass() const override
	{
		return UNeDOClothingSimulationFactory::StaticClass();
	}
};

IMPLEMENT_MODULE(FNeDOModule, NeDO)
