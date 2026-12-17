// "nedo.Test [dt] [iterations] [seconds]": the towel of Extras/truth.py on the plugin's GPU solver, logging the same
// line as truth.py so that the two can be compared. Not in shipping builds.

#include "ClothPhysicalMeshData.h"
#include "Containers/Ticker.h"
#include "HAL/IConsoleManager.h"
#include "NeDOSolver.h"

#if !UE_BUILD_SHIPPING

namespace
{
struct FTowelTest
{
	TSharedPtr<FNeDOCloth, ESPMode::ThreadSafe> Cloth;
	TArray<TSharedPtr<FNeDOCloth, ESPMode::ThreadSafe>> Copies; // more towels beside it, to measure the cost
	TArray<FVector3f> Rest;
	TArray<FIntPoint> Edges;
	TArray<int32> Pins;
	float Dt = 1.f / 120.f;
	int32 Iterations = 10, Steps = 0, Step = 0;
	uint64 FirstFrame = 0, LastReported = 0;
	FTSTicker::FDelegateHandle Handle;

	bool Tick(float)
	{
		if (Step < Steps)
		{
			const float T = (Step + 1) * Dt;
			FNeDOFrame Frame;
			Frame.Anim = Rest;
			for (int32 P : Pins) Frame.Anim[P].X += .25f * FMath::Sin(4.f * T);
			Frame.Material.Iterations = Iterations;
			Frame.Material.SubstepRate = 1.f / Dt;
			Frame.Material.Drag = 0;
			const float Mu = 10.f, Area = 20.f;
			Frame.Material.Mu = Mu;
			Frame.Material.Bulk = Mu + Area;
			Frame.Material.Slope = (Frame.Material.Bulk * (1e-10f - 1.f) - Mu) / 2e-10f;
			Frame.DeltaSeconds = Dt;
			Frame.bReset = Step == 0;
			for (const auto& Copy : Copies) { FNeDOFrame Same = Frame; Copy->Submit(MoveTemp(Same)); }
			Cloth->Submit(MoveTemp(Frame));
			if (Step == 0) FirstFrame = GFrameCounter;
			++Step;
		}
		FNeDOResult Result;
		if (Cloth->Latest(Result) && Result.Frame != LastReported)
		{
			LastReported = Result.Frame;
			const int32 Done = int32(Result.Frame - FirstFrame) + 1;
			const int32 Every = FMath::Max(1, FMath::RoundToInt(.1f / Dt));
			if (Done % Every == 1 || Every == 1 || Done == Steps)
			{
				float Lowest = 1e9f, Max = 0, Sum = 0;
				for (const FVector3f& P : Result.Positions) Lowest = FMath::Min(Lowest, P.Y);
				for (const FIntPoint& E : Edges)
				{
					const float Ratio = (Result.Positions[E.X] - Result.Positions[E.Y]).Size() / (Rest[E.X] - Rest[E.Y]).Size();
					Max = FMath::Max(Max, Ratio);
					Sum += Ratio;
				}
				UE_LOG(LogTemp, Display, TEXT("NeDOTest: t %5.2f  lowest %+.3f  stretch max %.3f mean %.3f"), Done * Dt, Lowest, Max, Sum / Edges.Num());
			}
			if (Done >= Steps)
			{
				UE_LOG(LogTemp, Display, TEXT("NeDOTest: done"));
				Cloth.Reset();
				Copies.Reset();
				return false;
			}
		}
		return true;
	}
};

TUniquePtr<FTowelTest> GTest;

FAutoConsoleCommand TestCommand(TEXT("nedo.Test"), TEXT("NeDO: steps Extras/truth.py's towel on the GPU solver: nedo.Test [dt] [iterations] [seconds] [towels]"),
	FConsoleCommandWithArgsDelegate::CreateLambda([](const TArray<FString>& Args)
	{
		GTest = MakeUnique<FTowelTest>();
		FTowelTest& T = *GTest;
		if (Args.Num() > 0) T.Dt = FCString::Atof(*Args[0]);
		if (Args.Num() > 1) T.Iterations = FCString::Atoi(*Args[1]);
		T.Steps = FMath::RoundToInt((Args.Num() > 2 ? FCString::Atof(*Args[2]) : 1.f) / T.Dt);

		// reference.towel(): 12 x 20 vertices over .5 x .8 m in the xy plane, hanging from its top row.
		const int32 Nx = 12, Ny = 20;
		FClothPhysicalMeshData Mesh;
		FPointWeightMap& Distances = Mesh.FindOrAddWeightMap(EWeightMapTargetCommon::MaxDistance);
		for (int32 J = 0; J < Ny; ++J)
			for (int32 I = 0; I < Nx; ++I)
			{
				const FVector3f Sim(-.25f + .5f * I / (Nx - 1), -.8f * J / (Ny - 1), 0);
				T.Rest.Add(Sim);
				Mesh.Vertices.Add(FVector3f(Sim.X, Sim.Z, Sim.Y) * 100.f); // Unreal axes, cm
				Distances.Values.Add(J == 0 ? 0.f : 1e6f);
				if (J == 0) T.Pins.Add(I);
			}
		for (int32 J = 0; J + 1 < Ny; ++J)
			for (int32 I = 0; I + 1 < Nx; ++I)
			{
				const uint32 A = J * Nx + I, B = A + 1, C = A + Nx, D = C + 1;
				const uint32 Tris[2][3] = { { A, C, B }, { B, C, D } }, Other[2][3] = { { A, C, D }, { A, D, B } };
				const auto& Pick = (I + J) % 2 ? Tris : Other;
				for (int32 K = 0; K < 2; ++K) Mesh.Indices.Append({ Pick[K][0], Pick[K][1], Pick[K][2] });
			}
		TSet<uint64> Seen;
		for (int32 K = 0; K < Mesh.Indices.Num(); K += 3)
			for (int32 C = 0; C < 3; ++C)
			{
				const uint32 P = Mesh.Indices[K + C], Q = Mesh.Indices[K + (C + 1) % 3];
				bool bAlready = false;
				Seen.Add(uint64(FMath::Min(P, Q)) << 32 | FMath::Max(P, Q), &bAlready);
				if (!bAlready) T.Edges.Add(FIntPoint(P, Q));
			}
		const TSharedRef<const FNeDOModel> Model = FNeDOModel::Build(Mesh, FVector3f::ZeroVector, .2f, .001f, .1f);
		T.Cloth = FNeDOSolver::Get().Add(Model, FVector::ZeroVector);
		for (int32 K = 1; K < (Args.Num() > 3 ? FCString::Atoi(*Args[3]) : 1); ++K) T.Copies.Add(FNeDOSolver::Get().Add(Model, FVector::ZeroVector));
		T.Handle = FTSTicker::GetCoreTicker().AddTicker(FTickerDelegate::CreateLambda([](float Delta) { return GTest && GTest->Tick(Delta); }));
		UE_LOG(LogTemp, Display, TEXT("NeDOTest: towel of %d vertices, dt %.4f, %d iterations, %d steps"), T.Rest.Num(), T.Dt, T.Iterations, T.Steps);
	}));
}

#endif
