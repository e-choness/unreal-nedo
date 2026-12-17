using UnrealBuildTool;

public class NeDO : ModuleRules
{
	public NeDO(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine", "ClothingSystemRuntimeInterface", "ClothingSystemRuntimeCommon" });
		PrivateDependencyModuleNames.AddRange(new[] { "ChaosCloth", "PhysicsCore", "Projects", "RenderCore", "RHI" });
	}
}
