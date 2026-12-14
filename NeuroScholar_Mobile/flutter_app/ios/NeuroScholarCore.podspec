# إعداد دمج نواة C++ ARM64 NEON مباشرة داخل تطبيق iPhone (ios/NeuroScholarCore.podspec)
Pod::Spec.new do |s|
  s.name             = 'NeuroScholarCore'
  s.version          = '1.0.0'
  s.summary          = 'ARM64 NEON Vector Retrieval & Sparse Attention C++ Core'
  s.description      = 'Formally verified offline AI engine for iOS.'
  s.homepage         = 'https://github.com/alirabhi-ux/NeuroSymbolic-Algo-Lab'
  s.license          = { :type => 'MIT' }
  s.author           = { 'Ali Rabhi' => 'dev@neuroscholar.app' }
  s.source           = { :path => '.' }
  s.source_files     = '../native/*.{h,cpp}'
  s.public_header_files = '../native/*.h'
  s.platform         = :ios, '13.0'
  s.pod_target_xcconfig = {
    'CLANG_CXX_LANGUAGE_STANDARD' => 'c++17',
    'GCC_OPTIMIZATION_LEVEL' => '3',
    'OTHER_CPLUSPLUSFLAGS' => '-O3 -ffast-math'
  }
end
